"""Lanza el trabajo largo de entrenamiento con instructor (DAgger) en una cuenta de Kaggle."""
import sys
from . import kaggle
account, name, flip, seeds0 = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
W = '/kaggle/working'
P = '--params stk_lab/expert_params.json'
TR17 = ('abyss black_forest candela_city cornfield_crossing fortmagma gran_paradiso_island hacienda lighthouse '
        'minigolf olivermath ravenbridge_mansion sandtrack scotland snowtuxpeak stk_enterprise volcano_island xr591')
EV = '?{PY} -m stk_lab.evaluate --agent agents/piloto/agent.json --agent-python {SYS} --laps 1 --max-seconds 200'
def evals(n):
    ck = f'{W}/bc_r{n}/last.pt'
    return [f'{EV} --checkpoint {ck} --tracks snowmountain cocoa_temple zengarden --seeds 1 2 3 --out {W}/r{n}_holdout',
            f'{EV} --checkpoint {ck} --tracks lighthouse sandtrack hacienda abyss black_forest volcano_island --seeds 1 2 --out {W}/r{n}_seen']
clean, push = ' '.join(seeds0[:2]), ' '.join(seeds0[2:])
cmds = [
    f'{{PY}} -m stk_lab.record_drive --out {W}/drive --tracks all --seeds {clean} --workers 4 {P} --tag _r0a',
    f'{{PY}} -m stk_lab.record_drive --out {W}/drive --tracks all --seeds {push} --workers 4 --perturb {P} --tag _r0b',
    f'{{SYS}} -m stk_lab.train_bc --data {W}/drive --out {W}/bc_r0 --epochs 8 --pretrained --lr 3e-4 --flip {flip} --max-minutes 95',
] + evals(0)
for n, seeds in ((1, '11 12'), (2, '21'), (3, '31'), (4, '41')):
    cmds += [
        f'?{{PY}} -m stk_lab.record_drive --out {W}/drive --tracks {TR17} --seeds {seeds} --workers 4 '
        f'--checkpoint {W}/bc_r{n-1}/last.pt {P} --tag _r{n}',
        f'?{{SYS}} -m stk_lab.train_bc --data {W}/drive --init {W}/bc_r{n-1}/last.pt --out {W}/bc_r{n} --epochs 3 '
        f'--lr 1e-4 --flip {flip} --max-minutes 45',
    ] + evals(n)
# Kaggle limita el número de archivos de salida: se empaquetan al final.
cmds += [f'?cd {W} && tar -cf drive.tar drive && rm -rf drive',
         f'?cd {W} && tar -cf evals.tar r*_holdout r*_seen && rm -rf r*_holdout r*_seen']
raise SystemExit(kaggle.push(account, name, cmds, torch=True))
