"""Lanza trabajos del proyecto en Kaggle (grabar bots, entrenar, medir) y consulta su estado.

El código del proyecto viaja DENTRO del propio script del notebook (comprimido), así cada cambio
se prueba sin tener que volver a subir datasets. Lo único fijo en Kaggle es el simulador (wheel).

Cuentas: por defecto 1 = kaggle.json y 2 = kaggle2.json; cada integrante puede definir las suyas en
kaggle_accounts.json (ver docs/GUIA_ENTRENAR.md).

Ejemplos (desde la raíz del proyecto, con el Python del sistema que tiene el CLI `kaggle`):
  python -m stk_lab.kaggle push --account 1 --name stk-test --cmd "{PY} -m stk_lab.record_bots --out /kaggle/working/bots --tracks lighthouse --seeds 1"
  python -m stk_lab.kaggle status --account 1 --name stk-test
  python -m stk_lab.kaggle logs --account 1 --name stk-test --tail 40
"""
from __future__ import annotations
import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ACCOUNTS = {
    1: {'file': 'kaggle.json', 'wheel_dataset': 'juanpedrovv/stk-agent-kit'},
    2: {'file': 'kaggle2.json', 'wheel_dataset': 'juanpedrovasquez/stk-sim-wheel'},
}
# Cada integrante puede declarar sus propias cuentas en kaggle_accounts.json (no se sube a git), p. ej.:
#   {"1": {"file": "kaggle.json", "wheel_dataset": "miusuario/stk-sim-wheel"}}
_LOCAL = ROOT / 'kaggle_accounts.json'
if _LOCAL.is_file():
    ACCOUNTS = {int(k): v for k, v in json.loads(_LOCAL.read_text(encoding='utf-8')).items()}
PAYLOAD_GLOBS = ('MarioKar/src/stk_agent/*.py', 'MarioKar/pyproject.toml', 'MarioKar/README.md',
                 'MarioKar/configs/*', 'stk_lab/*.py', 'stk_lab/*.json', 'agents/*/*.py', 'agents/*/*.json', 'refs/*.json', 'refs/geo/*.npz')

BOOTSTRAP = r'''
"""Generado por stk_lab.kaggle: desempaqueta el código del proyecto y ejecuta los comandos."""
import base64, glob, io, json, os, subprocess, sys, time, zipfile
PAYLOAD = "__PAYLOAD__"
COMMANDS = __COMMANDS__
NEED_SIM = __NEED_SIM__
NEED_TORCH = __NEED_TORCH__
CODE, VENV = '/tmp/code', '/tmp/venv'
t0 = time.time()
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(CODE)
env = dict(os.environ)
env['PYTHONPATH'] = CODE + ':' + CODE + '/MarioKar/src'
env['PYTHONUNBUFFERED'] = '1'


def sh(cmd, check=True):
    print('\n$ ' + cmd, flush=True)
    code = subprocess.run(cmd, shell=True, env=env, cwd=CODE).returncode
    if code and check:
        print(f'FALLO (código {code}): {cmd}', flush=True)
        raise SystemExit(1)
    return code


PY = sys.executable
if NEED_SIM:
    wheels = glob.glob('/kaggle/input/**/*manylinux*.whl', recursive=True)
    if not wheels:
        raise SystemExit('No se encontró el wheel del simulador en /kaggle/input')
    sh('pip install -q uv')
    sh(f'uv venv {VENV} --python 3.11 --seed -q')
    PY = VENV + '/bin/python'
    sh(f'{PY} -m pip install -q "{wheels[0]}" && {PY} -m pip install -q -e {CODE}/MarioKar pillow')
    # Render por la GPU: el contenedor trae la librería EGL de NVIDIA pero no la registra.
    lib = (glob.glob('/usr/local/nvidia/lib64/libEGL_nvidia.so.0') + ['libEGL_nvidia.so.0'])[0]
    json.dump({'file_format_version': '1.0.0', 'ICD': {'library_path': lib}}, open('/tmp/10_nvidia.json', 'w'))
    env['__EGL_VENDOR_LIBRARY_FILENAMES'] = '/tmp/10_nvidia.json'
    if NEED_TORCH:   # para que nuestro piloto pueda conducir dentro del mismo proceso que el simulador
        sh(f'{PY} -m pip install -q torch torchvision')
    # La primera vez el motor descarga los gráficos del juego desde GitHub: si la red falla, reintenta.
    for attempt in range(4):
        if sh(f'{PY} -m stk_lab.simcheck', check=False) == 0:
            break
        print(f'simcheck falló (intento {attempt + 1}); reintento en 30 s', flush=True)
        time.sleep(30)
    else:
        raise SystemExit('El simulador no arrancó tras 4 intentos')
print(f'Preparación: {time.time() - t0:.0f} s', flush=True)
for cmd in COMMANDS:
    optional = cmd.startswith('?')   # '?' delante: si falla, se sigue con lo demás
    sh(cmd.lstrip('?').replace('{PY}', PY).replace('{SYS}', sys.executable), check=not optional)
print(f'TODO OK en {(time.time() - t0) / 60:.1f} min', flush=True)
'''


def kaggle_env(account):
    cfg = json.loads((ROOT / ACCOUNTS[account]['file']).read_text())
    env = dict(os.environ)
    env.pop('KAGGLE_CONFIG_DIR', None)
    env['KAGGLE_USERNAME'], env['KAGGLE_KEY'] = cfg['username'], cfg['key']
    env['PYTHONIOENCODING'] = 'utf-8'
    return env, cfg['username']


def kaggle_cli(account, *args, capture=True):
    env, user = kaggle_env(account)
    exe = shutil.which('kaggle')
    if not exe:
        raise SystemExit('No se encontró el CLI `kaggle` en el PATH')
    r = subprocess.run([exe, *args], env=env, capture_output=capture, text=True, encoding='utf-8', errors='replace')
    out = ((r.stdout or '') + (r.stderr or '')) if capture else ''
    return '\n'.join(l for l in out.splitlines() if 'outdated' not in l.lower()), r.returncode


def payload_b64():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        for pattern in PAYLOAD_GLOBS:
            for path in sorted(ROOT.glob(pattern)):
                if path.is_file() and '__pycache__' not in path.parts:
                    z.write(path, path.relative_to(ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode('ascii')


def push(account, name, commands, gpu=True, sim=True, kernel_sources=(), dataset_sources=(), timeout=None,
         torch=False):
    _, user = kaggle_env(account)
    script = (BOOTSTRAP.replace('__PAYLOAD__', payload_b64())
              .replace('__COMMANDS__', json.dumps(list(commands)))
              .replace('__NEED_SIM__', 'True' if sim else 'False')
              .replace('__NEED_TORCH__', 'True' if torch else 'False'))
    datasets = list(dataset_sources) + ([ACCOUNTS[account]['wheel_dataset']] if sim else [])
    meta = {'id': f'{user}/{name}', 'title': name, 'code_file': 'job.py', 'language': 'python',
            'kernel_type': 'script', 'is_private': True, 'enable_gpu': bool(gpu), 'enable_internet': True,
            'dataset_sources': datasets, 'competition_sources': [],
            'kernel_sources': [s if '/' in s else f'{user}/{s}' for s in kernel_sources]}
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, 'job.py').write_text(script, encoding='utf-8')
        Path(tmp, 'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
        args = ['kernels', 'push', '-p', tmp]
        if gpu:
            args += ['--accelerator', 'NvidiaTeslaT4']
        if timeout:
            args += ['-t', str(int(timeout))]
        out, code = kaggle_cli(account, *args)
    print(out.strip())
    return code


def status(account, name):
    _, user = kaggle_env(account)
    out, _ = kaggle_cli(account, 'kernels', 'status', f'{user}/{name}')
    return out.strip().splitlines()[-1] if out.strip() else ''


def logs(account, name):
    _, user = kaggle_env(account)
    out, _ = kaggle_cli(account, 'kernels', 'logs', f'{user}/{name}')
    start = out.find('[')
    if start < 0:
        return out
    raw = out[start:]
    for candidate in (raw, raw.rstrip().rstrip(',') + ']'):
        try:
            return ''.join(row.get('data', '') for row in json.loads(candidate))
        except json.JSONDecodeError:
            continue
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description='Trabajos del proyecto en Kaggle')
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('push', 'status', 'logs', 'output', 'delete'):
        c = sub.add_parser(name)
        c.add_argument('--account', type=int, required=True, help='número de cuenta (ver ACCOUNTS / kaggle_accounts.json)')
        c.add_argument('--name', required=True)
        if name == 'push':
            c.add_argument('--cmd', action='append', required=True,
                           help='comando; {PY} = Python con el simulador, {SYS} = Python de Kaggle (con torch)')
            c.add_argument('--no-gpu', action='store_true')
            c.add_argument('--no-sim', action='store_true', help='no instalar el simulador (solo entrenar)')
            c.add_argument('--torch', action='store_true', help='instalar torch junto al simulador (piloto al volante)')
            c.add_argument('--kernel-source', action='append', default=[],
                           help='notebook cuya salida se monta como entrada (p. ej. el que grabó los datos)')
            c.add_argument('--dataset-source', action='append', default=[])
            c.add_argument('--timeout', type=int)
        if name == 'logs':
            c.add_argument('--tail', type=int, default=60)
            c.add_argument('--grep')
        if name == 'output':
            c.add_argument('--dest', required=True)
            c.add_argument('--pattern', help='expresión regular de archivos a bajar')
    args = p.parse_args(argv)
    if args.command == 'push':
        return push(args.account, args.name, args.cmd, not args.no_gpu, not args.no_sim,
                    args.kernel_source, args.dataset_source, args.timeout, args.torch)
    if args.command == 'status':
        print(status(args.account, args.name))
    elif args.command == 'logs':
        lines = logs(args.account, args.name).splitlines()
        if args.grep:
            import re
            lines = [l for l in lines if re.search(args.grep, l)]
        print('\n'.join(l[:400] for l in lines[-args.tail:]))
    elif args.command == 'delete':
        # Única forma de cancelar un notebook atascado en cola: borrarlo y relanzarlo con otro nombre.
        _, user = kaggle_env(args.account)
        out, code = kaggle_cli(args.account, 'kernels', 'delete', f'{user}/{args.name}', '-y')
        print(out.strip())
        return code
    elif args.command == 'output':
        _, user = kaggle_env(args.account)
        extra = ['--file-pattern', args.pattern] if args.pattern else []
        out, code = kaggle_cli(args.account, 'kernels', 'output', f'{user}/{args.name}', '-p', args.dest, *extra)
        print(out[-2000:])
        return code
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
