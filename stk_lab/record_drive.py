r"""Graba carreras donde conduce el instructor o nuestro piloto, y SIEMPRE anota qué haría el instructor.

Es la pieza central del entrenamiento "con instructor":
  - Ronda 0: conduce el instructor (con empujones al azar para que haya situaciones variadas).
  - Rondas siguientes: conduce nuestro piloto; en cada instante el instructor anota la acción correcta
    para ESA situación. Si el piloto se pierde más de 2 s, el instructor toma el volante hasta volver.
Así el piloto aprende qué hacer justo en las situaciones a las que él mismo llega (método DAgger).

Hasta 4 karts con cámara por carrera, en la dificultad del curso (2).

Ejemplo local:
  .venv\Scripts\python.exe -m stk_lab.record_drive --out data/drive_test --tracks lighthouse --seeds 1 --perturb
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .record_bots import EVERY, downscale2, encode_jpeg, perturb_pose, run_job_subprocess

POLICY_TICKS = 2


class Student:
    """Nuestro piloto conduciendo varios karts a la vez (misma lógica de imágenes que agents/piloto/agent.py)."""

    def __init__(self, checkpoint, slots):
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'agents' / 'piloto'))
        import pilot_model as PM
        self.torch, self.PM = torch, PM
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.model = PM.PilotNet(state['config']['backbone'], pretrained=False)
        self.model.load_state_dict(state['model'])
        self.model.to(self.device).eval()
        self.gap = PM.FRAME_GAP_TICKS // POLICY_TICKS
        self.history = {s: deque(maxlen=self.gap * (PM.FRAMES - 1) + 1) for s in slots}
        self.style = torch.ones(len(slots), dtype=torch.long, device=self.device)
        self.slots = list(slots)

    def act(self, frames):
        """frames: dict slot -> RGB uint8 (360, 640, 3). Devuelve dict slot -> acción."""
        torch, PM = self.torch, self.PM
        xs = []
        with torch.no_grad():
            for s in self.slots:
                f = PM.downscale2(torch.from_numpy(np.ascontiguousarray(frames[s])).to(self.device).permute(2, 0, 1))
                self.history[s].append(f)
                h = list(self.history[s])
                xs.append(torch.cat([h[max(len(h) - 1 - k * self.gap, 0)] for k in range(PM.FRAMES)], 0))
            steer, buttons, _ = self.model.act(torch.stack(xs), self.style)
        out = {}
        for i, s in enumerate(self.slots):
            on = {name: bool(buttons[i, j] > 0.5) for j, name in enumerate(PM.BUTTONS)}
            out[s] = dict(steer=float(steer[i].clamp(-1, 1)), acceleration=1.0 if on['acceleration'] else 0.0,
                          brake=on['brake'], nitro=on['nitro'], drift=on['drift'], fire=on['fire'],
                          rescue=on['rescue'])
        return out


def node_features(geo, k):
    """Pistas de la carretera para la imagen (como trackgeo.features, pero siguiendo el mapa de tramos)."""
    from .trackgeo import LOOKAHEADS
    loc = np.asarray(k['location'], np.float64)
    f = np.asarray(k['front'], np.float64) - loc
    fwd = np.array([f[0], f[2]])
    n = np.linalg.norm(fwd)
    fwd = fwd / n if n > 1e-6 else np.array([0.0, 1.0])
    right = np.array([fwd[1], -fwd[0]])
    here = geo.walk(k.get('node'), loc, 0.0) or geo.center(k['distance_down_track'])
    c, d, width = here
    lateral = float(np.dot([loc[0] - c[0], loc[2] - c[2]], [d[1], -d[0]]) / max(width / 2.0, 1e-3))
    heading = float(np.arctan2(fwd[0] * d[1] - fwd[1] * d[0], np.dot(fwd, d)))
    out = [float(np.clip(lateral, -3.0, 3.0)), heading]
    for look in LOOKAHEADS:
        p = (geo.walk(k.get('node'), loc, look) or geo.center(k['distance_down_track'] + look))[0]
        v = np.array([p[0] - loc[0], p[2] - loc[2]])
        out += [float(np.dot(v, right)), float(np.dot(v, fwd))]
    return np.asarray(out, np.float32)


def record_race(job, out_dir):
    from stk_agent.backend import PySTKBackend
    from stk_agent.config import RaceSettings, Participant
    from . import expert, telemetry, trackgeo
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = RaceSettings(track=job['track'], laps=int(job.get('laps', 1)), num_karts=8,
                            difficulty=int(job.get('difficulty', 2)), seed=int(job['seed']), player_slot=0,
                            reverse=bool(job.get('reverse', False)), max_seconds=float(job.get('max_seconds', 240)))
    rng = np.random.default_rng(int(job['seed']) * 1000 + len(job['track']))
    slots = sorted(int(s) for s in rng.choice(settings.num_karts, size=int(job.get('cams', 4)), replace=False))
    parts = [Participant(f'a{s}', s) for s in slots]
    every, hz = int(job.get('every', EVERY)), settings.tick_hz
    perturb = bool(job.get('perturb', False))
    params = job.get('params')
    backend = PySTKBackend(settings)
    started = time.perf_counter()
    try:
        start = backend.reset(settings, parts)
        snap = start['snapshot']
        geo = trackgeo.TrackGeo(start['track'])
        roster = {r['slot']: r['kart'] for r in start['roster']}
        student = Student(job['checkpoint'], slots) if job.get('checkpoint') else None
        # La herramienta oficial lee la imagen en TODOS los ticks y eso cambia un poco lo que se ve (HUD, cámara).
        render_every = 1 if job.get('render_all') else POLICY_TICKS if student else every
        experts = {s: expert.Expert(geo, params, settings.reverse, hz) for s in slots}
        recs = {s: telemetry.Recorder(s, hz) for s in slots}
        frames, ticks, aux, applied, driver = ({s: [] for s in slots} for _ in range(5))
        pushes = {s: [] for s in slots}
        items_near = {s: [] for s in slots}
        karts_near = {s: [] for s in slots}
        next_push = {s: None for s in slots}
        done = {s: False for s in slots}
        lost = {s: 0 for s in slots}          # ticks seguidos fuera de pista o parado
        fine = {s: 0 for s in slots}          # ticks seguidos bien, mientras el instructor tiene el volante
        takeover = {s: False for s in slots}
        held = {s: None for s in slots}
        neutral = dict(steer=0.0, acceleration=0.0, brake=False, nitro=False, drift=False, fire=False, rescue=False)
        max_ticks = int(settings.max_seconds * hz)
        tick = 0
        while True:
            state = snap['state']
            racing = state.get('phase') in telemetry.RACING_PHASES
            if student is not None and tick % POLICY_TICKS == 0 and snap['rgb']:
                held = student.act({s: snap['rgb'][f'a{s}'] for s in slots})
            actions = {}
            for s in slots:
                k = telemetry.kart_row(state, s)
                if done[s] or k['has_finished_race']:
                    done[s] = True
                    actions[f'a{s}'] = neutral
                    continue
                near = expert.near_items(state['items'], k)
                others = expert.near_karts(state['karts'], k)
                label = experts[s].act(k, racing, near, others)
                recs[s].add(state, label)
                items_near[s].append(near)
                karts_near[s].append(others)
                if racing:
                    bad = (not k['is_on_road'] and not k['jumping']) or k['speed'] < 1.5
                    lost[s] = lost[s] + 1 if bad else 0
                    fine[s] = fine[s] + 1 if not bad else 0
                    if lost[s] > 2.0 * hz:
                        takeover[s] = True
                    elif takeover[s] and fine[s] > 1.0 * hz:
                        takeover[s] = False
                use_expert = student is None or takeover[s] or held[s] is None or not racing
                act = dict(label if use_expert else held[s])
                act['fire'] = bool(act['fire']) and (tick // 4) % 2 == 0     # pulsaciones, no mantenido
                actions[f'a{s}'] = act
                applied[s].append([float(act[n]) for n in telemetry.ACTION_COLS[:7]])
                driver[s].append(1 if use_expert else 0)
                if tick % every == 0:
                    frames[s].append(encode_jpeg(downscale2(snap['rgb'][f'a{s}'])))
                    ticks[s].append(tick)
                    aux[s].append(node_features(geo, k))
                if perturb and racing:
                    if next_push[s] is None:
                        next_push[s] = tick + int(rng.uniform(3.0, 6.0) * hz)
                    elif tick >= next_push[s]:
                        pose = perturb_pose(k, geo, rng)
                        if pose is not None:
                            backend.world.set_kart_location(s, *pose)
                            pushes[s].append(tick)
                        next_push[s] = tick + int(rng.uniform(3.0, 6.0) * hz)
            if all(done.values()) or tick >= max_ticks or not snap['running']:
                break
            tick += 1
            snap = backend.step(actions, render=(tick % render_every == 0))
        wall = time.perf_counter() - started
        names = telemetry.enum_names()
        mode = 'student' if student else 'expert'
        tag = (f"{job['track']}_d{settings.difficulty}_{'rev' if settings.reverse else 'fwd'}_"
               f"{mode}{job.get('tag', '')}{'_push' if perturb else ''}_s{job['seed']}")
        results = []
        for s in slots:
            tel = recs[s].result(track=job['track'], seed=int(job['seed']), difficulty=settings.difficulty,
                                 laps=settings.laps, reverse=settings.reverse, source=mode, labels='expert',
                                 kart=roster.get(s), track_length=geo.length, every=every, finished=bool(done[s]),
                                 size=[settings.width // 2, settings.height // 2], names=names, perturbed=perturb,
                                 expert_params=params)
            blob = b''.join(frames[s])
            offsets = np.cumsum([0] + [len(f) for f in frames[s]]).astype(np.int64)
            path = out_dir / f'{tag}_k{s}.npz'
            np.savez(path, jpeg=np.frombuffer(blob, np.uint8), offsets=offsets,
                     frame_tick=np.asarray(ticks[s], np.int32), perturb_tick=np.asarray(pushes[s], np.int32),
                     aux=np.asarray(aux[s], np.float32).reshape(len(ticks[s]), -1),
                     data=tel['data'], phase=tel['phase'], actions=tel['actions'],
                     applied=np.asarray(applied[s], np.float32), driver=np.asarray(driver[s], np.int8),
                     items_near=np.asarray(items_near[s], np.float32).reshape(-1, expert.ITEM_SLOTS, 3),
                     karts_near=np.asarray(karts_near[s], np.float32).reshape(-1, expert.KART_SLOTS, 3),
                     meta=np.asarray(json.dumps(tel['meta'])))
            d = np.asarray(driver[s])
            results.append({'file': path.name, 'frames': len(ticks[s]), 'bytes': len(blob),
                            'finished': bool(done[s]), 'slot': s,
                            'expert_drove': round(float(d.mean()), 3) if len(d) else None})
        return {'ok': True, 'job': job, 'ticks': tick, 'ticks_per_s': round(tick / max(wall, 1e-6), 1),
                'files': results}
    finally:
        backend.close()


def main(argv=None):
    p = argparse.ArgumentParser(description='Grabar carreras con el instructor anotando la acción correcta')
    p.add_argument('--out', required=True)
    p.add_argument('--single', help='(interno) un trabajo en JSON')
    p.add_argument('--tracks', nargs='+', default=['all'])
    p.add_argument('--seeds', nargs='+', type=int, default=[1])
    p.add_argument('--checkpoint', help='pesos de nuestro piloto: si se da, conduce él y el instructor anota')
    p.add_argument('--params', help='JSON con los parámetros ajustados del instructor')
    p.add_argument('--perturb', action='store_true')
    p.add_argument('--reverse', action='store_true')
    p.add_argument('--laps', type=int, default=1)
    p.add_argument('--difficulty', type=int, default=2, help='0 fácil, 1 media, 2 difícil (la de siempre)')
    p.add_argument('--cams', type=int, default=4)
    p.add_argument('--render-all', action='store_true', help='leer la imagen en todos los ticks, como la herramienta oficial')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--max-seconds', type=float, default=240)
    p.add_argument('--timeout', type=float, default=1800)
    p.add_argument('--tag', default='')
    args = p.parse_args(argv)

    if args.single:
        try:
            result = record_race(json.loads(args.single), args.out)
        except Exception as e:
            import traceback
            result = {'ok': False, 'job': json.loads(args.single), 'error': traceback.format_exc()[-800:] or str(e)}
        print('RESULT ' + json.dumps(result), flush=True)
        return 0 if result['ok'] else 1

    tracks = args.tracks
    if tracks == ['all']:
        tracks = [x.stem for x in sorted(Path('refs').glob('*.json')) if x.stem != 'mines']
    params = json.loads(Path(args.params).read_text()) if args.params else None
    jobs = [dict(track=t, seed=s, reverse=args.reverse, laps=args.laps, difficulty=args.difficulty, render_all=args.render_all, cams=args.cams, perturb=args.perturb,
                 max_seconds=args.max_seconds, params=params, tag=args.tag,
                 checkpoint=str(Path(args.checkpoint).resolve()) if args.checkpoint else None)
            for t in tracks for s in args.seeds]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f'{len(jobs)} carreras, {args.workers} en paralelo -> {out}', flush=True)
    started = time.perf_counter()
    results = []
    run = lambda j: run_job_subprocess(j, out, args.timeout, module='stk_lab.record_drive')
    with ThreadPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(run, jobs)):
            results.append(r)
            j = r['job']
            if r['ok']:
                n = sum(f['frames'] for f in r['files'])
                fin = sum(f['finished'] for f in r['files'])
                drove = np.mean([f['expert_drove'] or 0 for f in r['files']])
                print(f"[{i + 1}/{len(jobs)}] {j['track']} s{j['seed']}: {n} imágenes, {fin}/{len(r['files'])} "
                      f"terminaron, instructor al volante {drove:.0%}, {r['ticks_per_s']} ticks/s", flush=True)
            else:
                print(f"[{i + 1}/{len(jobs)}] {j['track']} s{j['seed']}: FALLÓ {r['error'][-300:]}", flush=True)
    ok = [r for r in results if r['ok']]
    files = [dict(f, track=r['job']['track'], seed=r['job']['seed']) for r in ok for f in r['files']]
    index = {'args': vars(args), 'races_ok': len(ok), 'races_failed': len(results) - len(ok),
             'failed': [{'job': {k: v for k, v in r['job'].items() if k != 'params'}, 'error': r['error'][-300:]}
                        for r in results if not r['ok']],
             'frames': int(sum(f['frames'] for f in files)),
             'jpeg_GB': round(sum(f['bytes'] for f in files) / 2**30, 3),
             'wall_minutes': round((time.perf_counter() - started) / 60, 1), 'files': files}
    mode = 'student' if args.checkpoint else 'expert'
    (out / f'index_d{args.difficulty}_{mode}{args.tag}.json').write_text(json.dumps(index, indent=1), encoding='utf-8')
    print(f"LISTO: {index['races_ok']} carreras, {index['frames']} imágenes, {index['jpeg_GB']} GB, "
          f"{index['wall_minutes']} min, fallidas {index['races_failed']}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
