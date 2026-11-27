"""Pone al instructor a correr contra los bots (sin dibujar, muy rápido) y lo mide con el medidor.

Sirve para saber si el instructor es buen conductor y para ajustar sus parámetros.

Ejemplo:
  .venv\\Scripts\\python.exe -m stk_lab.expert_run --tracks all --seeds 1 --out runs/expert_v0
"""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import numpy as np
from . import events, expert, report, telemetry, trackgeo

HZ = 60


def run_race(pystk2, track, seed, params=None, difficulty=2, laps=1, num_karts=8, max_seconds=300.0,
             reverse=False, kart='tux', use_items=True):
    from stk_agent.backend import extract_world
    slot = random.Random(seed * 7919 + len(track)).randrange(num_karts)
    cfg = pystk2.RaceConfig()
    cfg.track, cfg.num_kart, cfg.laps, cfg.seed, cfg.difficulty = track, num_karts, laps, seed, difficulty
    cfg.reverse = reverse
    cfg.step_size, cfg.num_cameras = 1.0 / HZ, 0
    while len(cfg.players) < num_karts:
        cfg.players.append(pystk2.PlayerConfig())
    karts = sorted(pystk2.list_karts())
    rng = np.random.default_rng(seed)
    for i in range(num_karts):
        pc = cfg.players[i]
        pc.kart = kart if i == slot else karts[int(rng.integers(len(karts)))]
        pc.controller = (pystk2.PlayerConfig.Controller.PLAYER_CONTROL if i == slot
                         else pystk2.PlayerConfig.Controller.AI_CONTROL)
        pc.camera_mode = pystk2.PlayerConfig.CameraMode.OFF
    race = pystk2.Race(cfg)
    race.start()
    world = pystk2.WorldState()
    tr = pystk2.Track()
    tr.update()
    geo = trackgeo.TrackGeo({'path_nodes': np.asarray(tr.path_nodes), 'path_distance': np.asarray(tr.path_distance),
                             'path_width': np.asarray(tr.path_width), 'length': tr.length,
                             'successors': [list(s) for s in tr.successors]})
    driver = expert.Expert(geo, params, reverse, HZ)
    rec = telemetry.Recorder(slot, HZ)
    action = pystk2.Action()
    try:
        race.step([action])
        for tick in range(int(max_seconds * HZ) + 600):
            world.update()
            state = extract_world(world)
            k = telemetry.kart_row(state, slot)
            a = driver.act(k, state['phase'] in telemetry.RACING_PHASES,
                           expert.near_items(state['items'], k) if use_items else None,
                           expert.near_karts(state['karts'], k))
            rec.add(state, a)
            if k['has_finished_race']:
                break
            for name, value in a.items():
                setattr(action, name, value)
            action.fire = bool(a['fire']) and (tick // 4) % 2 == 0
            race.step([action])
    finally:
        race.stop()
        del race
    return rec.result(track=track, seed=seed, difficulty=difficulty, laps=laps, source='expert',
                      track_length=geo.length, reverse=reverse)


def evaluate(pystk2, tracks, seeds, params=None, names=None, refs='refs', **kw):
    rows = []
    for track in tracks:
        ref_path = Path(refs) / f'{track}.json'
        ref = json.loads(ref_path.read_text())['segment_times'] if ref_path.is_file() else None
        for seed in seeds:
            tel = run_race(pystk2, track, seed, params, **kw)
            rows.append({'track': track, 'seed': seed, 'metrics': events.analyze(tel, names, ref)['metrics']})
    return rows


def score(rows):
    """Menor es mejor: tiempo medio por metro (s/m), con castigo fuerte por no terminar."""
    vals = []
    for r in rows:
        m = r['metrics']
        if not m.get('valid'):
            vals.append(1.0)
            continue
        pace = m['tiempo_s'] / max(m['avance_m'], 1.0)
        vals.append(pace if m['termino'] else max(pace, 0.12) + 0.05)
    return float(np.mean(vals))


def main(argv=None):
    p = argparse.ArgumentParser(description='Medir al instructor contra los bots')
    p.add_argument('--tracks', nargs='+', default=['all'])
    p.add_argument('--seeds', nargs='+', type=int, default=[1])
    p.add_argument('--difficulty', type=int, default=2)
    p.add_argument('--laps', type=int, default=1)
    p.add_argument('--params', help='JSON con parámetros del instructor')
    p.add_argument('--no-items', action='store_true', help='ignorar los objetos de la pista (para comparar)')
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)
    import pystk2
    pystk2.init(pystk2.GraphicsConfig.none())
    names = telemetry.enum_names()
    tracks = [x.stem for x in sorted(Path('refs').glob('*.json'))] if args.tracks == ['all'] else args.tracks
    params = json.loads(Path(args.params).read_text()) if args.params else None
    rows = evaluate(pystk2, tracks, args.seeds, params, names, difficulty=args.difficulty, laps=args.laps,
                    use_items=not args.no_items)
    pystk2.clean()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = report.summarize(rows)
    (out / 'report.json').write_text(json.dumps({'summary': summary, 'races': rows, 'score': score(rows)},
                                                indent=1, default=str), encoding='utf-8')
    print(report.to_text(summary, 'Instructor'))
    print(f'puntuación (s por metro, menor es mejor): {score(rows):.4f}')


if __name__ == '__main__':
    main()
