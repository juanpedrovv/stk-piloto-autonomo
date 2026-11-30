"""Elige el mejor piloto de un torneo en una pista: lee las carpetas s_<piloto> y copia sus pesos.

Uso: python -m stk_lab.pick_best <carpeta_resultados> <carpeta_pesos> <destino.pt>
Criterio: menor puesto medio (una carrera sin terminar cuenta como último); desempata la velocidad media.
"""
import glob
import json
import os
import shutil
import sys

results, weights, dest = sys.argv[1:4]
rows = []
for d in sorted(glob.glob(os.path.join(results, 's_*'))):
    ms = [json.load(open(f))['metrics'] for f in glob.glob(os.path.join(d, '*.events.json'))]
    if not ms:
        continue
    pos = [m['posicion_final'] if m.get('termino') else 8 for m in ms]
    rows.append((sum(pos) / len(pos), -sum(m['velocidad_media'] for m in ms) / len(ms), os.path.basename(d)[2:], pos))
rows.sort()
for mean, speed, name, pos in rows:
    print(f'{name:16s} puesto medio {mean:.2f}  vel {-speed:.1f}  puestos {pos}', flush=True)
if not rows:
    raise SystemExit('sin resultados')
best = rows[0][2]
shutil.copy(os.path.join(weights, best + '.pt'), dest)
print('ELEGIDO', best, flush=True)
