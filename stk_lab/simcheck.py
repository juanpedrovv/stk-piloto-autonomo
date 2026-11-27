"""Comprueba que el simulador dibuja rápido (por GPU). Si va lento, es que cayó a render por CPU."""
from __future__ import annotations
import sys
import time


def main(min_ticks_per_s=60.0, steps=300):
    from stk_agent.backend import PySTKBackend
    from stk_agent.config import RaceSettings, Participant
    from stk_agent.types import Action
    cfg = RaceSettings(track='lighthouse', laps=1, num_karts=8, difficulty=2, seed=1, player_slot=0)
    backend = PySTKBackend(cfg)
    try:
        backend.reset(cfg, [Participant('agent', 0)])
        action = {'agent': Action(acceleration=1.0).as_dict()}
        for _ in range(30):
            backend.step(action)
        t0 = time.perf_counter()
        for _ in range(steps):
            snap = backend.step(action)
        rate = steps / (time.perf_counter() - t0)
        image = snap['rgb']['agent']
    finally:
        backend.close()
    print(f'SIMCHECK: {rate:.0f} ticks/s con 1 cámara; imagen {image.shape}, brillo medio {image.mean():.0f}',
          flush=True)
    if rate < min_ticks_per_s:
        print('SIMCHECK: demasiado lento -> el render está yendo por CPU, no por la GPU.', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
