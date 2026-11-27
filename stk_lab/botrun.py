"""Corre carreras de los bots del juego SIN dibujar (muy rápido) y guarda su telemetría.

Usos:
  - Medir a los bots con el mismo medidor que a nuestros pilotos (línea base).
  - Construir la referencia de tiempos por tramo de cada pista (el mejor bot en cada tramo).

Ejemplo (desde la raíz del proyecto):
  .venv\\Scripts\\python.exe -m stk_lab.botrun --tracks lighthouse sandtrack --seeds 1 2 --difficulty 3 --out runs/bots_d3 --save-ref refs
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from . import events, report, telemetry

HZ = 60


def run_race(pystk2, track, seed, difficulty, laps, num_karts=8, max_seconds=600.0, kart=None):
    from stk_agent.backend import extract_world
    cfg = pystk2.RaceConfig()
    cfg.track, cfg.num_kart, cfg.laps, cfg.seed, cfg.difficulty = track, num_karts, laps, seed, difficulty
    cfg.step_size, cfg.num_cameras = 1.0 / HZ, 0
    while len(cfg.players) < num_karts:
        cfg.players.append(pystk2.PlayerConfig())
    karts = sorted(pystk2.list_karts())
    rng = np.random.default_rng(seed)
    for i in range(num_karts):
        pc = cfg.players[i]
        pc.kart = kart or karts[int(rng.integers(len(karts)))]
        pc.controller = pystk2.PlayerConfig.Controller.AI_CONTROL
        pc.camera_mode = pystk2.PlayerConfig.CameraMode.OFF
    race = pystk2.Race(cfg)
    race.start()
    world = pystk2.WorldState()
    track_obj = pystk2.Track()
    track_obj.update()
    length = float(track_obj.length)
    recs = [telemetry.Recorder(i, HZ) for i in range(num_karts)]
    try:
        for _ in range(int(max_seconds * HZ) + 600):
            race.step()
            world.update()
            state = extract_world(world)
            for i, rec in enumerate(recs):
                a = race.get_kart_action(i)
                rec.add(state, {k: getattr(a, k) for k in telemetry.ACTION_COLS})
            if all(k['has_finished_race'] for k in state['karts']):
                break
    finally:
        race.stop()
        del race
    return [rec.result(track=track, seed=seed, difficulty=difficulty, laps=laps, source='bot',
                       track_length=length, kart=cfg.players[i].kart) for i, rec in enumerate(recs)]


def main(argv=None):
    p = argparse.ArgumentParser(description='Carreras de bots sin render + telemetría + referencia por tramos')
    p.add_argument('--tracks', nargs='+', required=True, help="pistas o 'all'")
    p.add_argument('--seeds', nargs='+', type=int, default=[1])
    p.add_argument('--difficulty', type=int, default=2, help='0-2 las del curso; 3 = máxima del juego')
    p.add_argument('--laps', type=int, default=1)
    p.add_argument('--out', required=True)
    p.add_argument('--save-ref', help='carpeta donde guardar la referencia por tramos (mejor tiempo por tramo)')
    p.add_argument('--keep-telemetry', action='store_true')
    args = p.parse_args(argv)

    import pystk2
    pystk2.init(pystk2.GraphicsConfig.none())
    names = telemetry.enum_names()
    tracks = (list(pystk2.list_tracks(pystk2.RaceConfig.RaceMode.NORMAL_RACE))
              if args.tracks == ['all'] else args.tracks)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for track in tracks:
        best = None
        for seed in args.seeds:
            try:
                tels = run_race(pystk2, track, seed, args.difficulty, args.laps)
            except Exception as e:  # una pista rota no debe tumbar el lote
                print(f'{track} seed {seed}: ERROR {type(e).__name__}: {e}', flush=True)
                continue
            for tel in tels:
                res = events.analyze(tel, names)
                rows.append({'track': track, 'seed': seed, 'slot': tel['meta']['slot'],
                             'kart': tel['meta']['kart'], 'metrics': res['metrics']})
                if res['metrics'].get('termino'):
                    seg = np.asarray([s['tiempo_s'] for s in res['segments']])
                    best = seg if best is None else np.minimum(best[:min(len(best), len(seg))],
                                                               seg[:min(len(best), len(seg))])
                if args.keep_telemetry:
                    telemetry.save(out / 'telemetry' / f"{track}_s{seed}_k{tel['meta']['slot']}.npz", tel)
            fin = [r['metrics']['tiempo_s'] for r in rows if r['track'] == track and r['seed'] == seed
                   and r['metrics'].get('termino')]
            print(f"{track} seed {seed}: terminaron {len(fin)}/8, mejor {min(fin):.1f} s" if fin
                  else f'{track} seed {seed}: nadie terminó', flush=True)
        if args.save_ref and best is not None:
            ref_dir = Path(args.save_ref)
            ref_dir.mkdir(parents=True, exist_ok=True)
            (ref_dir / f'{track}.json').write_text(json.dumps({
                'track': track, 'difficulty': args.difficulty, 'laps': args.laps, 'seeds': args.seeds,
                'segment_m': events.RULES['segment_m'], 'source': 'mejor bot en cada tramo',
                'segment_times': [round(float(x), 4) for x in best]}))
    pystk2.clean()
    summary = report.summarize(rows)
    (out / 'report.json').write_text(json.dumps({'args': vars(args), 'summary': summary, 'races': rows},
                                                indent=1, default=str), encoding='utf-8')
    print(report.to_text(summary, f'Bots dificultad {args.difficulty}'))


if __name__ == '__main__':
    main()
