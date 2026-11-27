r"""Entrenamiento con la receta que funcionó (comprobada con la prueba controlada del 27 de nov.):

- instructor SIN esquivar karts (esquivar empeora al piloto: puesto 7,5 frente a 4,1),
- solo sentido normal, carreras de 1 vuelta para grabar, las 20 pistas,
- datos acumulados ronda a ronda, medición a 3 vueltas con dos semillas que nunca se entrenan.

Modos:
  continue: parte de un piloto ya entrenado (notebook o dataset de la misma cuenta).
  scratch : reconstruye desde cero (red preentrenada en ImageNet) con la receta completa.

Uso:
  python -m stk_lab.launch_v3 <cuenta> <nombre> continue <kernel_o_dataset> <patrón_pesos> <semilla> [rondas]
  python -m stk_lab.launch_v3 <cuenta> <nombre> scratch  -                  -               <semilla> [rondas]
"""
import sys
from . import kaggle

account, name, mode, source, pattern, seed = sys.argv[1:7]
rounds = int(sys.argv[7]) if len(sys.argv) > 7 else 4
account, seed = int(account), int(seed)
W, D, INIT = '/kaggle/working', '/tmp/drive', '/tmp/init.pt'
P = '--params stk_lab/expert_params_nopass.json'
EV = ('{PY} -m stk_lab.evaluate --agent agents/piloto/agent.json --agent-python {SYS} --tracks all20 --laps 3 '
      '--max-seconds 420')


def evaluate(ck, tag):
    return (f'?{EV} --seeds 101 --checkpoint {ck} --out {W}/eval_{tag}_a & '
            f'{EV} --seeds 102 --checkpoint {ck} --out {W}/eval_{tag}_b & wait')


cmds = [f'mkdir -p {D} {W}/ckpt']
kernel_sources, dataset_sources = [], []
if mode == 'continue':
    (dataset_sources if '/' in source else kernel_sources).append(source)
    cmds += [f"F=$(find /kaggle/input -path '{pattern}' | head -1); test -n \"$F\" && cp \"$F\" {INIT} && ls -la {INIT}",
             # ancla: el instructor conduciendo (con empujones), para no olvidar la conducción limpia
             f'?{{PY}} -m stk_lab.record_drive --out {D} --tracks all --seeds {seed} --workers 4 {P} --cams 3 '
             f'--perturb --tag _e']
    prev = INIT
else:
    cmds += [f'{{PY}} -m stk_lab.record_drive --out {D} --tracks all --seeds {seed} {seed + 1} --workers 4 {P} --tag _ea',
             f'{{PY}} -m stk_lab.record_drive --out {D} --tracks all --seeds {seed + 2} {seed + 3} {seed + 4} --workers 4 '
             f'{P} --perturb --tag _eb',
             f'{{SYS}} -m stk_lab.train_bc --data {D} --out {W}/bc_r0 --holdout none --epochs 8 --pretrained --lr 3e-4 '
             f'--flip 0.0 --max-minutes 95',
             f'cp {W}/bc_r0/last.pt {W}/ckpt/r0.pt',
             evaluate(f'{W}/bc_r0/last.pt', 'r0')]
    prev = f'{W}/bc_r0/last.pt'
for n in range(1, rounds + 1):
    cmds += [f'?{{PY}} -m stk_lab.record_drive --out {D} --tracks all --seeds {seed + 10 * n} {seed + 10 * n + 1} '
             f'--workers 4 {P} --checkpoint {prev} --tag _r{n}',
             f'?{{SYS}} -m stk_lab.train_bc --data {D} --init {prev} --out {W}/bc_r{n} --holdout none --epochs 3 '
             f'--lr 1e-4 --flip 0.0 --max-minutes 50',
             f'?cp {W}/bc_r{n}/last.pt {W}/ckpt/r{n}.pt',
             evaluate(f'{W}/bc_r{n}/last.pt', f'r{n}')]
    prev = f'{W}/bc_r{n}/last.pt'
cmds += [f'?cd {W} && tar -cf evals.tar eval_* && rm -rf eval_* bc_r*',
         f'?ls -la {W} {W}/ckpt && du -sh {W}']
raise SystemExit(kaggle.push(account, name, cmds, torch=True, kernel_sources=kernel_sources,
                             dataset_sources=dataset_sources))
