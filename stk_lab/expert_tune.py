r"""Ajusta los parámetros del instructor probando variantes en carreras rápidas (sin dibujar).

Cada variante corre en todas las pistas contra los bots; se queda la que termina siempre y más rápido.

Ejemplo:
  .venv\Scripts\python.exe -m stk_lab.expert_tune --generations 8 --workers 5 --out runs/expert_tune
"""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from . import expert, expert_run

_STATE = {}


def _init():
    import pystk2
    pystk2.init(pystk2.GraphicsConfig.none())
    _STATE['pystk2'] = pystk2


def _eval(job):
    params, tracks, seeds, difficulty = job
    rows = expert_run.evaluate(_STATE['pystk2'], tracks, seeds, params, names=None, refs='refs', difficulty=difficulty)
    return expert_run.score(rows), sum(bool(r['metrics'].get('termino')) for r in rows), len(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--generations', type=int, default=8)
    p.add_argument('--population', type=int, default=10)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--sigma', type=float, default=0.18)
    p.add_argument('--seeds', nargs='+', type=int, default=[1])
    p.add_argument('--start', help='JSON de parámetros desde el que partir')
    p.add_argument('--difficulty', type=int, default=2)
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tracks = [x.stem for x in sorted(Path('refs').glob('*.json')) if x.stem != 'mines']
    best = dict(expert.DEFAULT)
    if args.start:
        best.update(json.loads(Path(args.start).read_text()))
    rng = np.random.default_rng(0)
    with mp.get_context('spawn').Pool(args.workers, initializer=_init) as pool:
        best_score, fin, n = pool.map(_eval, [(best, tracks, args.seeds, args.difficulty)])[0]
        print(f'inicio: puntuación {best_score:.4f}, termina {fin}/{n}', flush=True)
        sigma = args.sigma
        for gen in range(args.generations):
            cands = []
            for _ in range(args.population):
                c = {k: float(v * np.exp(sigma * rng.standard_normal())) for k, v in best.items()}
                cands.append(c)
            results = pool.map(_eval, [(c, tracks, args.seeds, args.difficulty) for c in cands])
            i = int(np.argmin([r[0] for r in results]))
            improved = results[i][0] < best_score
            if improved:
                best, (best_score, fin, n) = cands[i], results[i]
                (out / 'best.json').write_text(json.dumps(best, indent=1))
            else:
                sigma *= 0.7
            print(f'generación {gen + 1}: mejor candidata {results[i][0]:.4f} ({results[i][1]}/{results[i][2]}) | '
                  f'vigente {best_score:.4f} ({fin}/{n}) | sigma {sigma:.3f}', flush=True)
    (out / 'best.json').write_text(json.dumps(best, indent=1))
    print('mejores parámetros:', json.dumps(best), flush=True)


if __name__ == '__main__':
    main()
