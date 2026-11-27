"""Graba a los bots del juego conduciendo: imagen + teclas que apretaron + datos de la pista.

Cada carrera pone cámara a varios bots a la vez. Por cada bot observado se guarda un archivo .npz con:
  - jpeg / offsets : las imágenes (reducidas a la mitad, 320x180) comprimidas en JPEG
  - frame_tick     : en qué instante (tick de 60 Hz) se tomó cada imagen
  - aux            : pistas de la carretera para cada imagen (ver trackgeo.AUX_COLS)
  - data/phase/actions : telemetría completa a 60 Hz (misma que usa el medidor) -> permite
                         detectar y descartar después los momentos malos del bot.

Ejemplo local (una carrera):
  .venv\\Scripts\\python.exe -m stk_lab.record_bots --out data/bots_test --tracks lighthouse --seeds 1 --difficulty 3
"""
from __future__ import annotations
import argparse
import io
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

EVERY = 4            # 1 imagen cada 4 ticks = 15 imágenes por segundo de juego
JPEG_QUALITY = 85


def downscale2(rgb):
    """Reduce a la mitad promediando bloques de 2x2 (lo mismo hará el piloto al jugar)."""
    h, w, _ = rgb.shape
    return rgb.reshape(h // 2, 2, w // 2, 2, 3).astype(np.uint16).sum((1, 3)).__floordiv__(4).astype(np.uint8)


def encode_jpeg(rgb):
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format='JPEG', quality=JPEG_QUALITY)
    return buf.getvalue()


def perturb_pose(k, geo, rng):
    """Empuja al kart fuera de su línea (posición lateral, rumbo y velocidad al azar) para grabar
    cómo se corrige el bot. Devuelve (posición, rotación, velocidad) o None si no conviene ahora."""
    if not k['is_on_road'] or k['jumping'] or k['speed'] < 8.0:
        return None
    loc = np.asarray(k['location'], np.float64)
    fwd = np.asarray(k['front'], np.float64) - loc
    yaw = float(np.arctan2(fwd[0], fwd[2]))
    c, d, width = geo.center(k['distance_down_track'])
    right = np.array([d[1], -d[0]])
    half = max(width / 2.0, 1.0)
    lateral = float(np.dot([loc[0] - c[0], loc[2] - c[2]], right) / half)
    shift = float(np.clip((rng.uniform(-0.95, 0.95) - lateral) * half, -2.3, 2.3))   # <3 m: no parece un rescate
    new = loc.copy()
    new[0] += shift * right[0]
    new[2] += shift * right[1]
    new[1] += 0.15
    yaw += float(np.radians(rng.uniform(-30.0, 30.0)))
    speed = float(k['speed']) * float(rng.uniform(0.75, 1.0))
    return [float(v) for v in new], [0.0, float(np.sin(yaw / 2)), 0.0, float(np.cos(yaw / 2))], speed


def build_states(telemetry_dir, out_path, every_s=1.0, dense_s=0.25, before_fail_s=3.0):
    """Lee carreras de NUESTRO piloto (telemetría del medidor) y elige en qué situaciones preguntar
    al bot "¿tú qué harías aquí?": una por segundo, y más seguidas en los 3 s previos a cada fallo."""
    from . import events, telemetry
    per_track = {}
    for path in sorted(Path(telemetry_dir).rglob('*.npz')):
        tel = telemetry.load(path)
        hz = tel['meta']['hz']
        racing = (tel['phase'] == 2) & ~(telemetry.column(tel, 'finished') > 0.5)
        if racing.sum() < hz:
            continue
        risky = events.lead_in_mask(tel, before_s=before_fail_s)
        idx = np.flatnonzero(racing)
        idx = idx[idx > idx[0] + 2 * hz]
        keep = (idx % int(every_s * hz) == 0) | (risky[idx] & (idx % int(dense_s * hz) == 0))
        idx = idx[keep]
        cols = [telemetry.column(tel, c)[idx] for c in ('x', 'y', 'z', 'yaw', 'speed')]
        rows = np.stack(cols, 1).astype(np.float32)
        rows = rows[np.isfinite(rows).all(1)]
        per_track.setdefault(tel['meta']['track'], []).append(rows)
    per_track = {k: np.concatenate(v) for k, v in per_track.items() if sum(len(x) for x in v)}
    np.savez(out_path, **per_track)
    return {k: int(len(v)) for k, v in per_track.items()}


def record_race(job, out_dir):
    from stk_agent.backend import PySTKBackend
    from stk_agent.config import RaceSettings, Participant
    from . import telemetry, trackgeo
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    difficulty = int(job['difficulty'])
    settings = RaceSettings(track=job['track'], laps=int(job.get('laps', 1)), num_karts=8,
                            difficulty=min(difficulty, 2), seed=int(job['seed']), player_slot=0,
                            reverse=bool(job.get('reverse', False)), max_seconds=float(job.get('max_seconds', 400)))
    if difficulty > 2:
        # El paquete del curso limita la dificultad a 0-2; el motor admite 3 (la máxima del juego).
        object.__setattr__(settings, 'difficulty', difficulty)
    rng = np.random.default_rng(int(job['seed']) * 1000 + len(job['track']))
    slots = sorted(int(s) for s in rng.choice(settings.num_karts, size=int(job.get('cams', 4)), replace=False))
    parts = [Participant(f'bot{s}', s, kind='bot') for s in slots]
    every = int(job.get('every', EVERY))
    hz = settings.tick_hz
    backend = PySTKBackend(settings)
    started = time.perf_counter()
    results = []
    try:
        start = backend.reset(settings, parts)
        snap = start['snapshot']
        geo = trackgeo.TrackGeo(start['track'])
        roster = {r['slot']: r['kart'] for r in start['roster']}
        recs = {s: telemetry.Recorder(s, hz) for s in slots}
        frames = {s: [] for s in slots}
        ticks = {s: [] for s in slots}
        aux = {s: [] for s in slots}
        done = {s: False for s in slots}
        perturb = bool(job.get('perturb', False))
        queue = None            # situaciones de nuestro piloto en las que colocar al bot (modo corrección)
        if job.get('states_file'):
            with np.load(job['states_file']) as z:
                rows = z[job['track']] if job['track'] in z.files else np.zeros((0, 5), np.float32)
            queue = [rows[i] for i in rng.permutation(len(rows))]
            perturb = True
        hold = int(float(job.get('hold_s', 2.5)) * hz)
        last_push = 0
        next_push = {s: None for s in slots}
        pushes = {s: [] for s in slots}
        max_ticks = int(settings.max_seconds * hz)
        tick = 0
        while True:
            state = snap['state']
            for s in slots:
                if done[s]:
                    continue
                k = telemetry.kart_row(state, s)
                a = backend.race.get_kart_action(s)
                recs[s].add(state, {name: getattr(a, name) for name in telemetry.ACTION_COLS})
                if tick % every == 0:
                    frames[s].append(encode_jpeg(downscale2(snap['rgb'][f'bot{s}'])))
                    ticks[s].append(tick)
                    aux[s].append(geo.features(k['location'], k['front'], k['distance_down_track'],
                                               settings.reverse))
                if k['has_finished_race']:
                    done[s] = True
                elif perturb and state.get('phase') in telemetry.RACING_PHASES:
                    if next_push[s] is None:
                        next_push[s] = tick + int(rng.uniform(2.0, 4.0) * hz)
                    elif tick >= next_push[s] and queue is not None:
                        if queue:
                            x, y, z_, yaw, speed = (float(v) for v in queue.pop())
                            backend.world.set_kart_location(
                                s, [x, y + 0.15, z_], [0.0, float(np.sin(yaw / 2)), 0.0, float(np.cos(yaw / 2))],
                                max(speed, 0.0))
                            pushes[s].append(tick)
                            last_push = tick
                        next_push[s] = tick + hold
                    elif tick >= next_push[s]:
                        pose = perturb_pose(k, geo, rng)
                        if pose is not None:
                            backend.world.set_kart_location(s, *pose)
                            pushes[s].append(tick)
                        next_push[s] = tick + int(rng.uniform(2.5, 5.0) * hz)
            if all(done.values()) or tick >= max_ticks or not snap['running']:
                break
            if queue is not None and not queue and tick >= last_push + hold:
                break
            # El motor solo dibuja las cámaras cuando se le piden las imágenes: se piden únicamente
            # en los instantes que se van a guardar (ahorra la mayor parte del tiempo de GPU).
            tick += 1
            snap = backend.step({}, render=(tick % every == 0))
        wall = time.perf_counter() - started
        names = telemetry.enum_names()
        tag = f"{job['track']}_d{difficulty}_{'rev' if settings.reverse else 'fwd'}{'_dag' if queue is not None else '_push' if perturb else ''}_s{job['seed']}"
        for s in slots:
            tel = recs[s].result(track=job['track'], seed=int(job['seed']), difficulty=difficulty,
                                 laps=settings.laps, reverse=settings.reverse, source='bot', kart=roster.get(s),
                                 track_length=geo.length, every=every, finished=bool(done[s]),
                                 size=[settings.width // 2, settings.height // 2], names=names,
                                 perturbed=perturb, corrections=queue is not None)
            blob = b''.join(frames[s])
            offsets = np.cumsum([0] + [len(f) for f in frames[s]]).astype(np.int64)
            path = out_dir / f'{tag}_k{s}.npz'
            np.savez(path, jpeg=np.frombuffer(blob, np.uint8), offsets=offsets,
                     frame_tick=np.asarray(ticks[s], np.int32),
                     perturb_tick=np.asarray(pushes[s], np.int32),
                     aux=np.asarray(aux[s], np.float32).reshape(len(ticks[s]), -1),
                     data=tel['data'], phase=tel['phase'], actions=tel['actions'],
                     meta=np.asarray(json.dumps(tel['meta'])))
            results.append({'file': path.name, 'frames': len(ticks[s]), 'bytes': len(blob),
                            'finished': bool(done[s]), 'slot': s, 'kart': roster.get(s)})
        return {'ok': True, 'job': job, 'ticks': tick, 'ticks_per_s': round(tick / max(wall, 1e-6), 1),
                'files': results}
    finally:
        backend.close()


def make_jobs(tracks, difficulty, seeds, reverse_seeds, laps, cams, every, max_seconds=400, perturb=False):
    jobs = []
    for track in tracks:
        for seed in seeds:
            jobs.append(dict(track=track, seed=seed, reverse=False, difficulty=difficulty, laps=laps,
                             cams=cams, every=every, max_seconds=max_seconds, perturb=perturb))
        for seed in reverse_seeds:
            jobs.append(dict(track=track, seed=seed, reverse=True, difficulty=difficulty, laps=laps,
                             cams=cams, every=every, max_seconds=max_seconds, perturb=perturb))
    return jobs


def run_job_subprocess(job, out_dir, timeout, module='stk_lab.record_bots'):
    """Cada carrera en su propio proceso: si una pista falla o se cuelga, no arrastra a las demás."""
    cmd = [sys.executable, '-m', module, '--single', json.dumps(job), '--out', str(out_dir)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        for line in reversed(r.stdout.splitlines()):
            if line.startswith('RESULT '):
                return json.loads(line[7:])
        return {'ok': False, 'job': job, 'error': (r.stderr or r.stdout)[-600:]}
    except subprocess.TimeoutExpired:
        return {'ok': False, 'job': job, 'error': 'timeout'}


def main(argv=None):
    p = argparse.ArgumentParser(description='Grabar bots con imagen')
    p.add_argument('--out', required=True)
    p.add_argument('--single', help='(interno) un trabajo en JSON')
    p.add_argument('--tracks', nargs='+', default=['all'])
    p.add_argument('--difficulty', type=int, default=3)
    p.add_argument('--seeds', nargs='*', type=int, default=[1])
    p.add_argument('--reverse-seeds', nargs='*', type=int, default=[])
    p.add_argument('--laps', type=int, default=1)
    p.add_argument('--cams', type=int, default=4)
    p.add_argument('--every', type=int, default=EVERY)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--timeout', type=float, default=1500)
    p.add_argument('--states', help='carpeta con telemetría de nuestro piloto: los bots se colocan en sus situaciones')
    p.add_argument('--tag', default='', help='sufijo para el índice de esta tanda')
    p.add_argument('--hold-s', type=float, default=2.5, help='segundos que se graba al bot tras colocarlo en cada situación')
    p.add_argument('--perturb', action='store_true', help='empujar a los bots fuera de su línea para grabar cómo se corrigen')
    p.add_argument('--max-seconds', type=float, default=400, help='tope de duración de cada carrera (segundos de juego)')
    args = p.parse_args(argv)

    if args.single:
        try:
            result = record_race(json.loads(args.single), args.out)
        except Exception as e:
            result = {'ok': False, 'job': json.loads(args.single), 'error': f'{type(e).__name__}: {e}'}
        print('RESULT ' + json.dumps(result), flush=True)
        return 0 if result['ok'] else 1

    tracks = args.tracks
    if tracks == ['all']:
        tracks = [p_.stem for p_ in sorted(Path('refs').glob('*.json'))]
        if not tracks:
            raise SystemExit("No hay refs/*.json para deducir la lista de pistas; pasa --tracks explícito")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    states_file = None
    if args.states:
        states_file = str((out / f'states{args.tag}.npz').resolve())
        counts = build_states(args.states, states_file)
        print('situaciones a corregir por pista:', counts, flush=True)
        tracks = [t_ for t_ in tracks if counts.get(t_)] if args.tracks != ['all'] else sorted(counts)
    jobs = make_jobs(tracks, args.difficulty, args.seeds, args.reverse_seeds, args.laps, args.cams, args.every,
                     args.max_seconds, args.perturb)
    if states_file:
        for j in jobs:
            j.update(states_file=states_file, laps=3, hold_s=args.hold_s)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f'{len(jobs)} carreras, {args.workers} en paralelo -> {out}', flush=True)
    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(lambda j: run_job_subprocess(j, out, args.timeout), jobs)):
            results.append(r)
            j = r['job']
            tag = f"{j['track']} {'rev' if j['reverse'] else 'fwd'} s{j['seed']}"
            if r['ok']:
                n = sum(f['frames'] for f in r['files'])
                fin = sum(f['finished'] for f in r['files'])
                print(f"[{i + 1}/{len(jobs)}] {tag}: {n} imágenes, {fin}/{len(r['files'])} terminaron, "
                      f"{r['ticks_per_s']} ticks/s", flush=True)
            else:
                print(f"[{i + 1}/{len(jobs)}] {tag}: FALLÓ {r['error'][-200:]}", flush=True)
    ok = [r for r in results if r['ok']]
    files = [dict(f, **{k: r['job'][k] for k in ('track', 'seed', 'reverse', 'difficulty')})
             for r in ok for f in r['files']]
    index = {'args': vars(args), 'races_ok': len(ok), 'races_failed': len(results) - len(ok),
             'failed': [{'job': r['job'], 'error': r['error'][-300:]} for r in results if not r['ok']],
             'frames': int(sum(f['frames'] for f in files)),
             'jpeg_GB': round(sum(f['bytes'] for f in files) / 2**30, 3),
             'wall_minutes': round((time.perf_counter() - started) / 60, 1), 'files': files}
    name = (f"index_d{args.difficulty}{'_rev' if args.reverse_seeds and not args.seeds else ''}"
            f"{'_dag' if args.states else '_push' if args.perturb else ''}{args.tag}.json")
    (out / name).write_text(json.dumps(index, indent=1), encoding='utf-8')
    print(f"LISTO: {index['races_ok']} carreras, {index['frames']} imágenes, {index['jpeg_GB']} GB, "
          f"{index['wall_minutes']} min, fallidas {index['races_failed']}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
