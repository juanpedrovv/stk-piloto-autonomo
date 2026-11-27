r"""Prueba corta y controlada: afinar un piloto ya bueno con UNA ronda de práctica corregida.

Igual que la receta de la noche del 25 (que funcionó): solo sentido normal, carreras de 1 vuelta.
Lo único que cambia entre las dos cuentas es el instructor que anota (con o sin esquivar karts),
para saber si eso fue lo que empeoró al piloto el 26.

Uso:
  python -m stk_lab.launch_ablation <cuenta> <nombre> <dataset> <archivo_pesos> <params.json> <semilla>
"""
import sys
from . import kaggle

account, name, dataset, weights, params, seed = sys.argv[1:7]
account, seed = int(account), int(seed)
W, D, INIT = '/kaggle/working', '/tmp/drive', '/tmp/init.pt'
P = f'--params {params}'
cmds = [
    f"F=$(find /kaggle/input -name '{weights}' | head -1); test -n \"$F\" && cp \"$F\" {INIT} && ls -la {INIT}",
    f'mkdir -p {D}',
    f'?{{PY}} -m stk_lab.record_drive --out {D} --tracks all --seeds {seed} --workers 4 {P} --cams 3 --perturb --tag _e',
    f'?{{PY}} -m stk_lab.record_drive --out {D} --tracks all --seeds {seed + 1} {seed + 2} --workers 4 {P} '
    f'--checkpoint {INIT} --tag _s',
    f'{{SYS}} -m stk_lab.train_bc --data {D} --init {INIT} --out {W}/bc --holdout none --epochs 3 --lr 1e-4 '
    f'--flip 0.0 --max-minutes 45',
    f'?{{PY}} -m stk_lab.evaluate --agent agents/piloto/agent.json --agent-python {{SYS}} --tracks all20 --seeds 101 '
    f'--laps 3 --max-seconds 420 --checkpoint {W}/bc/last.pt --out {W}/eval3',
    f'?cd {W} && rm -f bc/best.pt && tar -cf eval3.tar eval3 && rm -rf eval3',
]
raise SystemExit(kaggle.push(account, name, cmds, torch=True, dataset_sources=[dataset]))
