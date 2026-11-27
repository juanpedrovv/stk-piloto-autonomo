r"""Torneo de selección: mide varios pilotos (y su combinación) en las mismas carreras de 3 vueltas.

Los pilotos van en el dataset privado `stk-candidates` de la cuenta indicada. Cada candidato corre
las 20 pistas con cada semilla; todos ven exactamente las mismas carreras.

Uso:
  python -m stk_lab.launch_tourney <cuenta> <nombre> <dataset> <semilla> [<semilla> ...]
"""
import sys
from . import kaggle

account, name, dataset, seeds = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
W, C = '/kaggle/working', '/tmp/c'
EV = ('{PY} -m stk_lab.evaluate --agent agents/piloto/agent.json --agent-python {SYS} --tracks all20 --laps 3 '
      '--max-seconds 420')
ens = ",".join(f'\\"{C}/{n}.pt\\"' for n in ('v3_cont_r4', 'abl_nopass', 'v3_scratch_r3'))
cands = {
    'r4': f'--checkpoint {C}/v3_cont_r4.pt',
    'abl': f'--checkpoint {C}/abl_nopass.pt',
    'sc3': f'--checkpoint {C}/v3_scratch_r3.pt',
    'ens': f'--checkpoint {C}/v3_cont_r4.pt --set "checkpoints=[{ens}]"',
}
cmds = [f"mkdir -p {C} && for n in v3_cont_r4 abl_nopass v3_scratch_r3; do "
        f"F=$(find /kaggle/input -name \"$n.pt\" | head -1); test -n \"$F\" && cp \"$F\" {C}/ || exit 1; done; ls -la {C}"]
for s in seeds:
    cmds.append(' & '.join(f'{EV} --seeds {s} {arg} --out {W}/t_{k}_{s}' for k, arg in cands.items()) + ' & wait')
cmds.append(f'?cd {W} && tar -cf tourney.tar t_* && rm -rf t_*')
raise SystemExit(kaggle.push(account, name, cmds, torch=True, dataset_sources=[dataset]))
