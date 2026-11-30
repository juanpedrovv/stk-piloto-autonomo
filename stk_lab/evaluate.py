"""El medidor: pone a correr a un piloto varias carreras y dice en qué puesto queda y dónde falla.

Usa el mismo mecanismo que la evaluación oficial del curso (agent.json + proceso aparte que solo
recibe la imagen RGB), pero además guarda el estado del juego en cada instante para detectar
fallos (salidas de pista, choques, rescates...) y aciertos (derrapes con premio, nitro, objetos).

Ejemplo (desde la raíz del proyecto):
  .venv\\Scripts\\python.exe -m stk_lab.evaluate --agent agents/acelera/agent.json --tracks lighthouse --seeds 1 --laps 1 --out runs/eval/acelera
"""
from __future__ import annotations
import argparse
import json
import os
import random
import time
from pathlib import Path
from . import events, report, telemetry


def load_reference(ref_dir, track):
    if not ref_dir:
        return None
    path = Path(ref_dir) / f'{track}.json'
    if not path.is_file():
        return None
    return json.loads(path.read_text())['segment_times']


def run_one(engine, worker, settings, slot, names, reference, video_path=None, action_timeout=10.0,
            render_all=False):
    from stk_agent.config import Participant
    from stk_agent.env import kart_state
    from stk_agent.types import Action
    name = worker.name
    start = engine.reset([Participant(name, slot)], settings)
    snap = start['snapshot']
    worker.reset()
    rec = telemetry.Recorder(slot, settings.tick_hz)
    writer = None
    if video_path:
        from stk_agent.video import VideoWriter
        writer = VideoWriter(video_path, settings.width, settings.height, settings.tick_hz)
    current = Action().as_dict()
    status = 'time_limit'
    try:
        while True:
            if writer:
                writer.write(snap['rgb'][name])
            if kart_state(snap['state'], slot)['has_finished_race']:
                rec.add(snap['state'], current)
                status = 'finished'
                break
            if snap['sim_time'] >= settings.max_seconds or not snap['running']:
                rec.add(snap['state'], current)
                break
            if snap['frame_id'] % settings.action_repeat == 0:
                worker.request(snap['rgb'][name])
                current = worker.receive(time.perf_counter() + action_timeout).as_dict()
            rec.add(snap['state'], current)
            # Solo se dibuja la imagen en los instantes en que el piloto la va a mirar (o si se graba vídeo).
            need_image = (render_all or writer is not None
                          or (snap['frame_id'] + 1) % settings.action_repeat == 0)
            snap = engine.step({name: current}, render=need_image)
    finally:
        if writer:
            writer.close()
    tel = rec.result(track=settings.track, seed=settings.seed, difficulty=settings.difficulty,
                     laps=settings.laps, source='agent', agent=name, status=status,
                     track_length=float(start['track']['length']),
                     kart=next((r['kart'] for r in start.get('roster', []) if r['slot'] == slot), None))
    return tel, events.analyze(tel, names, reference)


def main(argv=None):
    p = argparse.ArgumentParser(description='Medidor de pilotos: carreras + fallos + aciertos')
    p.add_argument('--agent', required=True, help='ruta al agent.json del piloto')
    p.add_argument('--config', default='MarioKar/configs/evaluation.json')
    p.add_argument('--tracks', nargs='+', required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[1])
    p.add_argument('--laps', type=int)
    p.add_argument('--max-seconds', type=float)
    p.add_argument('--slot', default='random', help="puesto de salida 0-7 o 'random' (reproducible por seed)")
    p.add_argument('--refs', default='refs', help='carpeta con referencias por tramo (stk_lab.botrun --save-ref)')
    p.add_argument('--out', required=True)
    p.add_argument('--video', action='store_true', help='guardar vídeo de cada carrera')
    p.add_argument('--reverse', action='store_true', help='correr las pistas en sentido inverso')
    p.add_argument('--render-all', action='store_true',
                   help='leer la imagen en todos los ticks, igual que la herramienta oficial (stk_agent play)')
    p.add_argument('--checkpoint', help='usar estos pesos en vez de los que indica el agent.json')
    p.add_argument('--set', action='append', default=[], metavar='CLAVE=VALOR', help='cambiar una opción del piloto (p. ej. style=0)')
    p.add_argument('--agent-python', help='intérprete para el proceso del piloto (p. ej. el de Kaggle con torch)')
    args = p.parse_args(argv)

    from stk_agent.agents import AgentWorker
    tracks = args.tracks
    if tracks in (['all'], ['all20']):      # las pistas del motor; 'all20' excluye mines (hace caer el motor)
        tracks = [x.stem for x in sorted(Path('refs').glob('*.json'))
                  if not (tracks == ['all20'] and x.stem == 'mines')]
    from stk_agent.config import RaceSettings
    from stk_agent.engine import Engine
    base = RaceSettings.load(args.config)
    changes = {k: v for k, v in (('laps', args.laps), ('max_seconds', args.max_seconds)) if v is not None}
    base = base.updated(**changes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = telemetry.enum_names()
    rows = []
    manifest_path = Path(args.agent).resolve()
    patched = None
    if args.checkpoint or args.agent_python or args.set:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if args.checkpoint:
            manifest.setdefault('config', {})['checkpoint'] = str(Path(args.checkpoint).resolve())
        for item in args.set:
            key, value = item.split('=', 1)
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
            manifest.setdefault('config', {})[key] = value
        if args.agent_python:
            manifest['python'] = args.agent_python
            # Ese intérprete debe poder importar stk_agent (solo usa numpy): se le pasa la ruta del código.
            import stk_agent
            src = str(Path(stk_agent.__file__).resolve().parent.parent)
            os.environ['PYTHONPATH'] = os.pathsep.join(x for x in (src, os.environ.get('PYTHONPATH')) if x)
        patched = manifest_path.with_name(f'_eval_{os.getpid()}_{int(time.time() * 1000)}.json')
        patched.write_text(json.dumps(manifest), encoding='utf-8')
        manifest_path = patched
    worker = AgentWorker(manifest_path, out / 'agent.log')
    engine = Engine(base.updated(seed=args.seeds[0]))
    try:
        for track in tracks:
            reference = load_reference(args.refs, track)
            for seed in args.seeds:
                slot = (random.Random(seed * 7919 + len(track)).randrange(base.num_karts)
                        if args.slot == 'random' else int(args.slot))
                settings = base.updated(track=track, seed=seed, player_slot=slot, reverse=bool(args.reverse))
                tag = f"{track}{'_rev' if args.reverse else ''}_s{seed}"
                started = time.perf_counter()
                tel, res = run_one(engine, worker, settings, slot, names, reference,
                                   out / f'{tag}.mp4' if args.video else None, render_all=args.render_all)
                telemetry.save(out / 'telemetry' / f'{tag}.npz', tel)
                (out / f'{tag}.events.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
                rows.append({'track': track, 'seed': seed, 'slot': slot, 'metrics': res['metrics']})
                m = res['metrics']
                print(f"{tag}: puesto {m.get('posicion_final')} | terminó {m.get('termino')} | "
                      f"{m.get('avance_m', 0):.0f} m en {m.get('tiempo_s', 0):.0f} s | "
                      f"fuera {m.get('fuera_pista_s', 0):.1f} s | rescates {m.get('rescates')} | "
                      f"choques {m.get('choques')} | real {time.perf_counter() - started:.0f} s", flush=True)
    finally:
        worker.close()
        engine.close()
        if patched is not None:
            patched.unlink(missing_ok=True)
    summary = report.summarize(rows)
    payload = {'agent': str(Path(args.agent).resolve()), 'args': vars(args), 'settings': base.as_dict(),
               'timing': worker.timing(), 'summary': summary, 'races': rows}
    (out / 'report.json').write_text(json.dumps(payload, indent=1, default=str), encoding='utf-8')
    text = report.to_text(summary, f'Piloto: {worker.name}')
    (out / 'report.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
