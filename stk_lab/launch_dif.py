r"""Día de la competencia: DAgger continuado en las tres dificultades (0 fácil, 1 media, 2 difícil).

La competencia puntúa en Fácil y Media y el piloto solo había practicado en Difícil. Misma receta de
launch_v3 (instructor sin esquivar, 1 vuelta, sentido normal, 20 pistas); lo único que cambia es la
dificultad de las carreras grabadas. Cada ronda se mide a 3 vueltas en Fácil, Media y Difícil.

Uso:
  python -m stk_lab.launch_dif <cuenta> <nombre> <kernel_o_dataset> <patrón_pesos> <semilla> [rondas] [mezcla p.ej. 1,1,2]
                               [ancla p.ej. 1] [pistas_extra ...]
"""
import sys
from . import kaggle

account, name, source, pattern, seed = sys.argv[1:6]
rounds = int(sys.argv[6]) if len(sys.argv) > 6 else 2
mix = [int(x) for x in (sys.argv[7] if len(sys.argv) > 7 else '0,1,2').split(',')]      # dificultades de cada ronda
anchor = [int(x) for x in (sys.argv[8] if len(sys.argv) > 8 else '0,1').split(',')]    # dificultades del ancla
extra = sys.argv[9:]          # pistas débiles: una carrera más por dificultad y ronda
account, seed = int(account), int(seed)
W, D, INIT = '/kaggle/working', '/tmp/drive', '/tmp/init.pt'
P = '--params stk_lab/expert_params_nopass.json'
REC = '{PY} -m stk_lab.record_drive --render-all --out ' + D + ' --workers 4 ' + P
EV = ('{PY} -m stk_lab.evaluate --agent agents/piloto/agent.json --agent-python {SYS} --tracks all20 --laps 3 '
      '--max-seconds 600 --seeds 101 --render-all')


def evaluate(ck, tag):
    return '?' + ' & '.join(f'{EV} --config stk_lab/eval_d{d}.json --checkpoint {ck} --out {W}/eval_{tag}_d{d}'
                            for d in (0, 1, 2)) + ' & wait'


kernel_sources, dataset_sources = [], []
(dataset_sources if '/' in source else kernel_sources).append(source)
cmds = [f'mkdir -p {D} {W}/ckpt',
        f"F=$(find /kaggle/input -path '{pattern}' | head -1); test -n \"$F\" && cp \"$F\" {INIT} && ls -la {INIT}"]
# ancla: el instructor conduciendo (con empujones) en Fácil y Media, para que el piloto vea la conducción limpia ahí
for d in anchor:
    cmds.append(f'?{REC} --tracks all --seeds {seed + d} --difficulty {d} --cams 3 --perturb --tag _e{d}')
prev = INIT
for n in range(1, rounds + 1):
    for i, d in enumerate(mix):
        s = seed + 10 * n + i
        cmds.append(f'?{REC} --tracks all --seeds {s} --difficulty {d} --checkpoint {prev} --tag _r{n}d{d}s{i}')
        if extra:
            cmds.append(f'?{REC} --tracks {" ".join(extra)} --seeds {s + 5} --difficulty {d} --checkpoint {prev} '
                        f'--tag _r{n}d{d}x{i}')
    cmds += [f'?{{SYS}} -m stk_lab.train_bc --data {D} --init {prev} --out {W}/bc_r{n} --holdout none --epochs 3 '
             f'--lr 1e-4 --flip 0.0 --max-minutes 45',
             f'?cp {W}/bc_r{n}/last.pt {W}/ckpt/r{n}.pt',
             evaluate(f'{W}/bc_r{n}/last.pt', f'r{n}'),
             f'?cd {W} && tar -cf evals_r{n}.tar eval_r{n}_*']
    prev = f'{W}/bc_r{n}/last.pt'
cmds += [f'?cd {W} && rm -rf eval_* bc_r* && ls -la {W} {W}/ckpt && du -sh {W}']
raise SystemExit(kaggle.push(account, name, cmds, torch=True, kernel_sources=kernel_sources,
                             dataset_sources=dataset_sources))
