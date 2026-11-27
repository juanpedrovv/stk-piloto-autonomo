r"""Guarda la geometría de cada pista en refs/geo/<pista>.npz (se hace una vez, sin dibujar).

Con esto el instructor puede volver a anotar grabaciones ya hechas sin necesidad del simulador.

  .venv\Scripts\python.exe -m stk_lab.geo_cache
"""
from __future__ import annotations
from pathlib import Path
import numpy as np


def load(track, root='refs/geo'):
    from .trackgeo import TrackGeo
    with np.load(Path(root) / f'{track}.npz') as f:
        return TrackGeo({k: f[k] for k in f.files})


def main():
    import pystk2
    pystk2.init(pystk2.GraphicsConfig.none())
    out = Path('refs/geo')
    out.mkdir(parents=True, exist_ok=True)
    for track in pystk2.list_tracks(pystk2.RaceConfig.RaceMode.NORMAL_RACE):
        cfg = pystk2.RaceConfig()
        cfg.track, cfg.num_kart, cfg.laps, cfg.step_size, cfg.num_cameras = track, 1, 1, 1 / 60, 0
        cfg.players[0].controller = pystk2.PlayerConfig.Controller.AI_CONTROL
        race = pystk2.Race(cfg)
        race.start()
        race.step()
        tr = pystk2.Track()
        tr.update()
        succ = [list(s) for s in tr.successors]
        offsets = np.concatenate(([0], np.cumsum([len(s) for s in succ]))).astype(np.int64)
        np.savez(out / f'{track}.npz', path_nodes=np.asarray(tr.path_nodes, np.float32),
                 path_distance=np.asarray(tr.path_distance, np.float32),
                 path_width=np.asarray(tr.path_width, np.float32).reshape(-1), length=np.float32(tr.length),
                 successor_offsets=offsets, successor_values=np.asarray([v for s in succ for v in s], np.int32))
        print(track, len(succ), 'tramos', flush=True)
        race.stop()
        del race
    pystk2.clean()


if __name__ == '__main__':
    main()
