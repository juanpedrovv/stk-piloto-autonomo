r"""Trabajo de Kaggle: fase de refuerzo (PPO) desde el mejor piloto + torneo de selección.

El torneo corre todos los candidatos en exactamente las mismas carreras de 3 vueltas (semillas que
nunca se usan para entrenar), así la comparación es justa.

Uso:
  python -m stk_lab.launch_rl <cuenta> <nombre> <dataset_candidatos> <minutos_rl> <semilla> [<semilla> ...]
"""
import sys
from . import kaggle

account, name, dataset, minutes, seeds = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5:]
W, C = '/kaggle/working', '/tmp/c'
EV = ('{PY} -m stk_lab.evaluate --agent agents/piloto/agent.json --agent-python {SYS} --tracks all20 --laps 3 '
      '--max-seconds 420')
ens = ",".join(f'\\"{C}/{n}.pt\\"' for n in ('v3_cont_r4', 'abl_nopass', 'v3_scratch_r3'))
cands = {
    'r4': f'--checkpoint {C}/v3_cont_r4.pt',
    'ens': f'--checkpoint {C}/v3_cont_r4.pt --set "checkpoints=[{ens}]"',
    'rl': f'--checkpoint {W}/rl/last.pt',
    'rlmid': f'--checkpoint {W}/rl/mid.pt',
}
cmds = [f"mkdir -p {C} && for n in v3_cont_r4 abl_nopass v3_scratch_r3; do "
        f"F=$(find /kaggle/input -name \"$n.pt\" | head -1); test -n \"$F\" && cp \"$F\" {C}/ || exit 1; done; ls -la {C}",
        f'{{PY}} -m stk_lab.rl_ppo --init {C}/v3_cont_r4.pt --out {W}/rl --minutes {minutes} --envs 4 --save-every 45',
        f'ls -la {W}/rl && tail -3 {W}/rl/log.jsonl',
        # piloto intermedio: la copia guardada a mitad de la práctica (por si el final se pasó de rosca)
        f'{{PY}} -m stk_lab.pick_mid {W}/rl']
for s in seeds:
    cmds.append('?' + ' & '.join(f'{EV} --seeds {s} {arg} --out {W}/t_{k}_{s}' for k, arg in cands.items()) + ' & wait')
cmds.append(f'?cd {W} && tar -cf tourney.tar t_* && rm -rf t_*')
raise SystemExit(kaggle.push(account, name, cmds, torch=True, dataset_sources=[dataset]))
