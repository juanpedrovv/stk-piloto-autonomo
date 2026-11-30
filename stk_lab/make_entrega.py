"""Arma el zip de entrega con el formato que pidió el profesor.

  nombre_grupo.zip -> nombre_grupo/{agent.json, agent.py, pilot_model.py, requirements.txt, weights/model.pt}

Uso (desde la raíz del proyecto):
  python -m stk_lab.make_entrega <nombre_grupo> [--weights agents/piloto/weights/model.pt]
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'agents' / 'piloto'
REQUIREMENTS = 'torch>=2.0\ntorchvision>=0.15\nnumpy\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('name', help='nombre del grupo (carpeta y zip)')
    p.add_argument('--weights', default=str(SRC / 'weights' / 'model.pt'))
    p.add_argument('--out', default=str(ROOT / 'entrega'))
    args = p.parse_args()
    out = Path(args.out)
    folder = out / args.name
    if folder.exists():
        shutil.rmtree(folder)
    (folder / 'weights').mkdir(parents=True)
    for name in ('agent.py', 'pilot_model.py'):
        shutil.copy(SRC / name, folder / name)
    shutil.copy(args.weights, folder / 'weights' / 'model.pt')
    manifest = {'name': args.name, 'entry': 'agent.py', 'class': 'Agent',
                'config': {'checkpoint': 'weights/model.pt'}}
    (folder / 'agent.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    (folder / 'requirements.txt').write_text(REQUIREMENTS, encoding='utf-8')
    target = out / f'{args.name}.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                z.write(path, path.relative_to(out).as_posix())
    print(f'{target} ({target.stat().st_size / 2**20:.1f} MB)')
    for info in zipfile.ZipFile(target).infolist():
        print(f'  {info.filename}  {info.file_size}')


if __name__ == '__main__':
    main()
