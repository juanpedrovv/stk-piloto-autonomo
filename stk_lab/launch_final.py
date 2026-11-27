r"""Tanda de entrenamiento en TODAS las pistas, en ambos sentidos, partiendo de un piloto ya entrenado.

Por qué: el motor solo trae estas 21 pistas (mines no funciona), así que la competencia saldrá de
ellas; lo que importa es que el piloto las domine todas, en cualquier sentido, salida y rivales.
La evaluación del curso es a 3 vueltas: se practica y se mide así (más tráfico, más adelantamientos).

Cada ronda: conduce el piloto en las 20 pistas (normal e inverso), el instructor (que ahora esquiva y
adelanta karts) anota y toma el volante si se pierde; se reentrena con todo lo acumulado; se mide en
las 20 pistas con semillas que nunca se usan para entrenar.

El piloto de partida va en un dataset privado de la misma cuenta (los notebooks que terminan en
"error" no se pueden usar como entrada, aunque hayan guardado sus archivos).

Uso (desde la raíz del proyecto):
  python -m stk_lab.launch_final <cuenta> <nombre> <dataset> <archivo_pesos> <flip> <semilla_base>
  python -m stk_lab.launch_final 2 stk-final-c juanpedrovasquez/stk-pilot-ckpt pilot_b_r2.pt 0.5 50
"""
import sys
from . import kaggle

account, name, dataset, weights, flip, base = sys.argv[1:7]
account, base = int(account), int(base)
W, D = '/kaggle/working', '/tmp/drive'      # /kaggle/working solo tiene 20 GB: los datos van a /tmp
P = '--params stk_lab/expert_params.json'
INIT = '/tmp/init.pt'
EV = '{PY} -m stk_lab.evaluate --agent agents/piloto/agent.json --agent-python {SYS} --tracks all20 --seeds 101'


def evaluate(ck, tag):
    # 3 vueltas en sentido normal (el formato del curso) y 1 vuelta en inverso, a la vez
    return (f'?{EV} --laps 3 --max-seconds 420 --checkpoint {ck} --out {W}/eval_{tag}_fwd3 & '
            f'{EV} --laps 1 --max-seconds 200 --checkpoint {ck} --reverse --out {W}/eval_{tag}_rev1 & wait')


def drive(ck, seed, tag, reverse=False):
    return (f'?{{PY}} -m stk_lab.record_drive --out {D} --tracks all --seeds {seed} --workers 4 {P} '
            f'--checkpoint {ck} --laps 3 --cams 2 --max-seconds 420 {"--reverse " if reverse else ""}--tag {tag}')


cmds = [
    # si no aparece el piloto de partida, se detiene aquí (sin '?'): no se gasta cuota en vano
    f"F=$(find /kaggle/input -name '{weights}' | head -1); test -n \"$F\" && cp \"$F\" {INIT} && ls -la {INIT}",
    f'mkdir -p {D} {W}/ckpt && df -h /tmp {W}',
    # datos del instructor nuevo conduciendo él mismo (adelantamientos limpios), 2 vueltas, ambos sentidos
    f'?{{PY}} -m stk_lab.record_drive --out {D} --tracks all --seeds {base} --workers 4 {P} --laps 2 --cams 3 '
    f'--max-seconds 300 --perturb --tag _r1e',
    f'?{{PY}} -m stk_lab.record_drive --out {D} --tracks all --seeds {base} --workers 4 {P} --laps 2 --cams 3 '
    f'--max-seconds 300 --reverse --tag _r1er',
    drive(INIT, base + 1, '_r1f'),
    drive(INIT, base + 1, '_r1r', reverse=True),
    f'{{SYS}} -m stk_lab.train_bc --data {D} --init {INIT} --out {W}/bc_r1 --holdout none --epochs 4 '
    f'--lr 1.5e-4 --flip {flip} --max-minutes 60',
    f'cp {W}/bc_r1/last.pt {W}/ckpt/r1.pt',
    evaluate(f'{W}/bc_r1/last.pt', 'r1'),
]
for n in (2, 3):
    prev = f'{W}/bc_r{n - 1}/last.pt'
    cmds += [drive(prev, base + 10 * n, f'_r{n}f'),
             drive(prev, base + 10 * n, f'_r{n}r', reverse=True),
             f'?{{SYS}} -m stk_lab.train_bc --data {D} --init {prev} --out {W}/bc_r{n} --holdout none --epochs 3 '
             f'--lr 1e-4 --flip {flip} --max-minutes 60',
             f'?cp {W}/bc_r{n}/last.pt {W}/ckpt/r{n}.pt',
             evaluate(f'{W}/bc_r{n}/last.pt', f'r{n}')]
cmds += [f'?cd {W} && tar -cf evals.tar eval_* && rm -rf eval_*',
         f'?cd {W} && rm -f bc_r*/best.pt && du -sh {W} && ls -la {W}/ckpt']
raise SystemExit(kaggle.push(account, name, cmds, torch=True, dataset_sources=[dataset]))
