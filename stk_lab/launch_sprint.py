r"""Sprint para un mapa ya revelado (día de la competencia), en UN solo trabajo de Kaggle (~60 min):

  1. torneo: corre los pilotos candidatos en la pista, en la dificultad indicada, mismas semillas, modo oficial;
  2. elige el mejor (stk_lab.pick_best) y lo pone a practicar esa pista con el instructor (DAgger);
  3. lo reentrena unos minutos con esa práctica MEZCLADA con carreras de todas las pistas (replay.tar del
     notebook stk-replay-*), para que no olvide las demás;
  4. mide al piloto afinado en las mismas semillas del torneo.

Uso:
  python -m stk_lab.launch_sprint <cuenta> <nombre> <dataset_pilotos> <notebook_replay> <pista> <dificultad>
                                  <params_instructor.json> <piloto> [<piloto> ...]      (pilotos sin .pt)
"""
import sys
from . import kaggle

account, name, dataset, replay, track, difficulty, params = sys.argv[1:8]
pilots = sys.argv[8:]
account, difficulty = int(account), int(difficulty)
W, D, C = '/kaggle/working', '/tmp/drive', '/tmp/c'
SEEDS = '201 202 203 204 205'
EV = (f'{{PY}} -m stk_lab.evaluate --agent agents/piloto/agent.json --agent-python {{SYS}} --config '
      f'stk_lab/eval_d{difficulty}.json --tracks {track} --laps 3 --max-seconds 600 --render-all --seeds {SEEDS}')
REC = (f'{{PY}} -m stk_lab.record_drive --render-all --out {D} --workers 4 --params {params} '
       f'--tracks {track} --difficulty {difficulty} --cams 4')
cmds = [f"mkdir -p {C} {D} && for n in {' '.join(pilots)}; do F=$(find /kaggle/input -name \"$n.pt\" | head -1); "
        f"test -n \"$F\" && cp \"$F\" {C}/ || exit 1; done; ls -la {C}",
        f"?R=$(find /kaggle/input -name replay.tar | head -1); test -n \"$R\" && tar -xf \"$R\" -C /tmp && ls {D} | wc -l",
        '?' + ' & '.join(f'{EV} --checkpoint {C}/{p}.pt --out {W}/s_{p}' for p in pilots) + ' & wait',
        f'{{PY}} -m stk_lab.pick_best {W} {C} /tmp/base.pt',
        f'?{REC} --seeds 301 302 303 304 305 306 307 308 --laps 2 --max-seconds 400 --checkpoint /tmp/base.pt --tag _s',
        f'?{REC} --seeds 311 312 313 314 --laps 1 --perturb --tag _e',
        f'?{{SYS}} -m stk_lab.train_bc --data {D} --init /tmp/base.pt --out {W}/tune --holdout none --epochs 2 --lr 5e-5 '
        f'--flip 0.0 --max-minutes 13',
        f'?cp {W}/tune/last.pt {W}/tuned.pt; rm -rf {W}/tune',
        f'?{EV} --checkpoint {W}/tuned.pt --out {W}/s_tuned',
        f'?cd {W} && tar -cf sprint.tar s_* && rm -rf s_*']
raise SystemExit(kaggle.push(account, name, cmds, torch=True, dataset_sources=[dataset], kernel_sources=[replay]))
