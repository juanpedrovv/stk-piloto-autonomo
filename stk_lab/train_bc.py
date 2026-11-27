"""Paso 3: entrenar al piloto para que COPIE a los bots grabados (aprendizaje por imitación).

Qué hace:
  - Carga las grabaciones (imagen + teclas + pistas de la carretera).
  - Descarta lo que el bot hizo justo antes de cada fallo (salirse, chocar, atascarse).
  - Aparta unas pistas que el piloto NUNCA ve al entrenar, para medir si generaliza a pistas nuevas.
  - Enseña a la red a predecir el volante y los botones, y además las pistas de la carretera.

Ejemplo local de humo (CPU, datos mínimos):
  python -m stk_lab.train_bc --data data/bots_test --out runs/bc_smoke --epochs 1 --holdout none --batch-chunks 4
"""
from __future__ import annotations
import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'agents' / 'piloto'))
import pilot_model as PM  # noqa: E402
from . import events, telemetry, trackgeo  # noqa: E402

DEFAULT_HOLDOUT = ('snowmountain', 'cocoa_temple', 'zengarden')   # nunca vistas al entrenar
AUX_SCALE = np.array([1.0, 1.0] + [10.0, 50.0] * 4 + [25.0, 1.0], np.float32)
AUX_FLIP = np.array([-1.0, -1.0] + [-1.0, 1.0] * 4 + [1.0, 1.0], np.float32)   # al espejar, cambia el signo lateral


def find_data(paths):
    """Carpetas con grabaciones. 'auto' = todas las montadas en Kaggle (/kaggle/input) con un índice."""
    out = []
    for path in paths:
        p = Path(path)
        if p.is_dir() and list(p.glob('*.npz')):
            out.append(p)
        elif path == 'auto':
            out += [Path(h).parent for h in glob.glob('/kaggle/input/**/index_d*.json', recursive=True)]
    out = sorted(set(out))
    if not out:
        raise SystemExit(f'No hay grabaciones en {paths}')
    return out


class Episodes:
    """Todas las grabaciones en memoria (los JPEG ocupan poco) + objetivos por imagen."""

    def __init__(self, files, log=print, expert_params=None):
        self.jpeg, self.offsets, self.meta = [], [], []
        self.steer, self.buttons, self.aux, self.weight, self.style = [], [], [], [], []
        dropped = total = 0
        t0 = time.time()
        for path in files:
            with np.load(path, allow_pickle=False) as f:
                meta = json.loads(str(f['meta']))
                ft = f['frame_tick']
                tel = {'data': f['data'], 'phase': f['phase'], 'actions': f['actions'], 'meta': meta}
                jpeg, offsets, aux = f['jpeg'], f['offsets'], f['aux']
                pushes = f['perturb_tick'] if 'perturb_tick' in f.files else ()
                items_near = f['items_near'] if 'items_near' in f.files else None
                karts_near = f['karts_near'] if 'karts_near' in f.files else None
            if len(ft) < PM.FRAMES + 1:
                continue
            if expert_params is not None and meta.get('labels') == 'expert':
                # Las anotaciones se recalculan con la versión vigente del instructor.
                from . import expert, geo_cache
                geos = self.__dict__.setdefault('_geos', {})
                if meta['track'] not in geos:
                    geos[meta['track']] = geo_cache.load(meta['track'])
                tel['actions'] = expert.relabel(tel, geos[meta['track']], expert_params, items_near, karts_near)
            act = tel['actions'][ft]
            if meta.get('labels') == 'expert':
                # Etiquetas del instructor: valen en CUALQUIER situación (también justo antes de un fallo).
                # Solo se omite el instante tras un empujón, mientras la cámara se recoloca.
                mask = np.zeros(len(tel['data']), bool)
                for i in np.asarray(pushes, int):
                    mask[i:i + int(0.3 * meta['hz'])] = True
                bad = mask[ft]
            else:
                bad = events.lead_in_mask(tel, pushes=pushes)[ft]
            speed = telemetry.column(tel, 'speed')[ft]
            on_road = telemetry.column(tel, 'on_road')[ft]
            self.jpeg.append(torch.from_numpy(jpeg.copy()))
            self.offsets.append(offsets.astype(np.int64))
            self.meta.append({'track': meta['track'], 'difficulty': meta['difficulty'],
                              'reverse': bool(meta.get('reverse')), 'file': Path(path).name})
            self.steer.append(act[:, telemetry.ACTION_COLS.index('steer')].astype(np.float32))
            self.buttons.append(np.stack([act[:, telemetry.ACTION_COLS.index(b)] for b in PM.BUTTONS], 1)
                                .astype(np.float32).clip(0, 1).round())
            self.aux.append(np.concatenate([aux, speed[:, None], on_road[:, None]], 1).astype(np.float32) / AUX_SCALE)
            self.weight.append((~bad).astype(np.float32))
            self.style.append(1 if meta.get('labels') == 'expert' or meta['difficulty'] >= 3
                              else 0 if meta.get('source') == 'bot' else 2)
            dropped += int(bad.sum())
            total += len(ft)
        self.frames = total
        log(f'{len(self.jpeg)} grabaciones, {total} imágenes, descartadas por preceder a un fallo: '
            f'{dropped} ({dropped / max(total, 1):.1%}); carga {time.time() - t0:.0f} s')

    def chunks(self, length, rng=None):
        """Lista de (episodio, inicio): trozos de imágenes consecutivas (se decodifica cada una 1 sola vez)."""
        out = []
        for e, offsets in enumerate(self.offsets):
            n = len(offsets) - 1
            shift = int(rng.integers(0, length)) if rng is not None else 0
            out += [(e, s) for s in range(shift, n, length)]
        if rng is not None:
            rng.shuffle(out)
        return out


def decode(ep, picks, device):
    """picks: lista de (episodio, índice de imagen). Devuelve (N, 3, 180, 320) uint8 en device."""
    from torchvision.io import decode_jpeg
    blobs = [ep.jpeg[e][ep.offsets[e][i]:ep.offsets[e][i + 1]] for e, i in picks]
    if device.type == 'cuda':
        try:
            return torch.stack(decode_jpeg(blobs, device=device))
        except Exception as error:  # sin nvjpeg: se decodifica en CPU
            if not getattr(decode, 'warned', False):
                print('decode_jpeg en GPU no disponible, uso CPU:', error, flush=True)
                decode.warned = True
    return torch.stack(decode_jpeg(blobs)).to(device)


def make_batch(ep, chunk_list, length, device):
    picks, index, rows = [], {}, []
    for e, start in chunk_list:
        n = len(ep.offsets[e]) - 1
        for i in range(start, min(start + length, n)):
            stack = [max(i - k, 0) for k in range(PM.FRAMES)]       # la más reciente primero
            for j in stack:
                if (e, j) not in index:
                    index[(e, j)] = len(picks)
                    picks.append((e, j))
            rows.append((e, i, [index[(e, j)] for j in stack]))
    images = decode(ep, picks, device)                               # cada imagen se decodifica una vez
    idx = torch.tensor([r[2] for r in rows], device=device)
    x = images[idx].flatten(1, 2).float() / 255.0                    # (B, 9, H, W)
    get = lambda arr: torch.from_numpy(np.stack([arr[e][i] for e, i, _ in rows])).to(device)
    return {'x': x, 'steer': get(ep.steer), 'buttons': get(ep.buttons), 'aux': get(ep.aux),
            'weight': get(ep.weight),
            'style': torch.tensor([ep.style[e] for e, _, _ in rows], device=device)}


def augment(b, flip_p, generator):
    x = b['x']
    n = x.shape[0]
    dev = x.device
    if flip_p > 0:   # espejo: una pista espejada es, para la red, una pista nueva
        flip = torch.rand(n, device=dev, generator=generator) < flip_p
        x = torch.where(flip.view(-1, 1, 1, 1), x.flip(-1), x)
        b['steer'] = torch.where(flip, -b['steer'], b['steer'])
        sign = torch.where(flip.view(-1, 1), torch.from_numpy(AUX_FLIP).to(dev).view(1, -1), torch.ones(1, 1, device=dev))
        b['aux'] = b['aux'] * sign
    # brillo, contraste y un pequeño desplazamiento (el mismo para las 3 imágenes de cada muestra)
    bright = 1 + (torch.rand(n, 1, 1, 1, device=dev, generator=generator) - 0.5) * 0.4
    contrast = 1 + (torch.rand(n, 1, 1, 1, device=dev, generator=generator) - 0.5) * 0.4
    mean = x.mean((1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean) * bright
    tint = 1 + (torch.rand(n, 3, 1, 1, device=dev, generator=generator) - 0.5) * 0.12
    x = (x * tint.repeat(1, PM.FRAMES, 1, 1)).clamp(0, 1)
    pad = 6
    x = F.pad(x, (pad, pad, pad, pad), mode='replicate')
    dx = int(torch.randint(0, 2 * pad + 1, (1,), generator=generator, device=dev))
    dy = int(torch.randint(0, 2 * pad + 1, (1,), generator=generator, device=dev))
    b['x'] = x[:, :, dy:dy + 180, dx:dx + 320]
    return b


def steer_target(steer, sigma=0.75):
    centers = PM.steer_centers(steer.device)
    width = centers[1] - centers[0]
    logits = -0.5 * ((steer.unsqueeze(1) - centers) / (sigma * width)) ** 2
    return logits.softmax(-1)


def loss_fn(out, b, pos_weight):
    w = b['weight']
    denom = w.sum().clamp(min=1.0)
    steer = -(steer_target(b['steer']) * out['steer'].float().log_softmax(-1)).sum(-1)
    buttons = F.binary_cross_entropy_with_logits(out['buttons'].float(), b['buttons'], pos_weight=pos_weight,
                                                 reduction='none').mean(-1)
    aux = F.smooth_l1_loss(out['aux'].float(), b['aux'], reduction='none').mean(-1)
    parts = {'steer': (steer * w).sum() / denom, 'buttons': (buttons * w).sum() / denom, 'aux': aux.mean()}
    return parts['steer'] + parts['buttons'] + 0.5 * parts['aux'], parts


@torch.no_grad()
def evaluate(model, ep, length, batch_chunks, device, pos_weight, amp):
    model.eval()
    chunks = ep.chunks(length)
    tot = {'loss': 0.0, 'steer_mae': 0.0, 'n': 0.0}
    tp = np.zeros(len(PM.BUTTONS)); fp = np.zeros_like(tp); fn = np.zeros_like(tp)
    for i in range(0, len(chunks), batch_chunks):
        b = make_batch(ep, chunks[i:i + batch_chunks], length, device)
        with torch.autocast(device.type, enabled=amp):
            out = model(b['x'], b['style'])
        loss, _ = loss_fn(out, b, pos_weight)
        w = b['weight']
        pred = (out['steer'].float().softmax(-1) * PM.steer_centers(device)).sum(-1)
        n = float(w.sum())
        tot['loss'] += float(loss) * n
        tot['steer_mae'] += float(((pred - b['steer']).abs() * w).sum())
        tot['n'] += n
        p = (out['buttons'].float() > 0) & (w.view(-1, 1) > 0)
        t = (b['buttons'] > 0.5) & (w.view(-1, 1) > 0)
        tp += (p & t).sum(0).cpu().numpy(); fp += (p & ~t).sum(0).cpu().numpy(); fn += (~p & t).sum(0).cpu().numpy()
    n = max(tot['n'], 1.0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return {'loss': tot['loss'] / n, 'steer_mae': tot['steer_mae'] / n,
            **{f'f1_{name}': float(f1[k]) for k, name in enumerate(PM.BUTTONS)}}


def main(argv=None):
    p = argparse.ArgumentParser(description='Entrenar al piloto copiando a los bots')
    p.add_argument('--data', nargs='+', default=['data/bots'], help="carpetas de grabaciones; 'auto' en Kaggle")
    p.add_argument('--expert-params', help='JSON del instructor: se recalculan con él las anotaciones al cargar')
    p.add_argument('--init', help='continuar desde este piloto ya entrenado en vez de empezar de cero')
    p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--chunk', type=int, default=8)
    p.add_argument('--batch-chunks', type=int, default=24)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--backbone', default='resnet18')
    p.add_argument('--pretrained', action='store_true', help='partir de una red que ya sabe ver (ImageNet)')
    p.add_argument('--holdout', nargs='*', default=list(DEFAULT_HOLDOUT), help="pistas apartadas; 'none' = ninguna")
    p.add_argument('--flip', type=float, default=0.5)
    p.add_argument('--fraction', type=float, default=1.0, help='usar solo esta parte de los datos (curva de aprendizaje)')
    p.add_argument('--max-files', type=int)
    p.add_argument('--max-minutes', type=float, help='parar con margen antes de agotar el tiempo')
    p.add_argument('--multi-gpu', action='store_true',
                   help='repartir en 2 GPU (en Kaggle falló con "CUDA misaligned address"; por defecto apagado)')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda'
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_file = (out / 'log.jsonl').open('a', encoding='utf-8')

    def log(msg, **record):
        print(msg, flush=True)
        if record:
            log_file.write(json.dumps(record) + '\n')
            log_file.flush()

    data_dirs = find_data(args.data)
    files = sorted(str(f) for d in data_dirs for f in d.glob('*.npz') if not f.name.startswith('states'))
    data_dir = ', '.join(str(d) for d in data_dirs)
    holdout = set() if args.holdout in (['none'], []) else set(args.holdout)
    track_of = lambda f: Path(f).name.split('_d')[0]
    val_files = [f for f in files if track_of(f) in holdout]
    train_files = [f for f in files if track_of(f) not in holdout]
    if args.fraction < 1.0:
        rng.shuffle(train_files)
        train_files = train_files[:max(1, int(len(train_files) * args.fraction))]
    if args.max_files:
        train_files, val_files = train_files[:args.max_files], val_files[:max(1, args.max_files // 4)]
    log(f'datos: {data_dir} | entrenar {len(train_files)} archivos | pistas apartadas {sorted(holdout)}: {len(val_files)} archivos | {device}')
    expert_params = json.loads(Path(args.expert_params).read_text()) if args.expert_params else None
    train = Episodes(train_files, log, expert_params)
    val = Episodes(val_files, log, expert_params) if val_files else None

    rate = np.concatenate(train.buttons).mean(0)
    pos_weight = torch.tensor(np.clip(np.sqrt((1 - rate) / np.maximum(rate, 1e-4)), 1.0, 5.0), dtype=torch.float32, device=device)
    log('frecuencia de cada botón: ' + ', '.join(f'{n} {r:.1%}' for n, r in zip(PM.BUTTONS, rate)))

    model = PM.PilotNet(args.backbone, args.pretrained and not args.init)
    if args.init:
        state = torch.load(args.init, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        log(f'continúo desde {args.init}')
    model = model.to(device).to(memory_format=torch.channels_last)
    raw_model = model
    if args.multi_gpu and device.type == 'cuda' and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)        # Kaggle da 2 GPU: se reparten cada lote
        log(f'usando {torch.cuda.device_count()} GPU')
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train.chunks(args.chunk)) / args.batch_chunks)
    total_steps = steps_per_epoch * args.epochs
    warmup = min(500, total_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else
                                              0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total_steps - warmup, 1))))
    scaler = torch.amp.GradScaler(enabled=amp)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    config = {'backbone': args.backbone, 'frames': PM.FRAMES, 'frame_gap_ticks': PM.FRAME_GAP_TICKS,
              'steer_bins': PM.STEER_BINS, 'buttons': PM.BUTTONS, 'aux_cols': list(trackgeo.AUX_COLS) + ['speed', 'on_road'],
              'aux_scale': AUX_SCALE.tolist(), 'holdout': sorted(holdout), 'args': vars(args)}
    log(f'{sum(p_.numel() for p_ in model.parameters()) / 1e6:.1f} M parámetros | {steps_per_epoch} pasos por época | {args.epochs} épocas')

    started = time.time()
    step, best = 0, float('inf')
    for epoch in range(args.epochs):
        model.train()
        chunks = train.chunks(args.chunk, rng)
        run = {'loss': 0.0, 'steer': 0.0, 'buttons': 0.0, 'aux': 0.0, 'n': 0}
        t0 = time.time()
        for i in range(0, len(chunks), args.batch_chunks):
            b = augment(make_batch(train, chunks[i:i + args.batch_chunks], args.chunk, device), args.flip, gen)
            b['x'] = b['x'].contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, enabled=amp):
                out_ = model(b['x'], b['style'])
            loss, parts = loss_fn(out_, b, pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run['loss'] += float(loss); run['n'] += 1
            for k in ('steer', 'buttons', 'aux'):
                run[k] += float(parts[k])
            if step % 200 == 0:
                n = run['n']
                seen = n * args.batch_chunks * args.chunk
                log(f'  época {epoch + 1} paso {step}/{total_steps} | pérdida {run["loss"] / n:.3f} '
                    f'(volante {run["steer"] / n:.3f}, botones {run["buttons"] / n:.3f}, pistas {run["aux"] / n:.3f}) | '
                    f'{seen / (time.time() - t0):.0f} imágenes/s')
            if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
                break
        record = {'epoch': epoch + 1, 'step': step, 'train_loss': run['loss'] / max(run['n'], 1),
                  'minutes': (time.time() - started) / 60}
        if val is not None:
            record.update({'val_' + k: v for k, v in evaluate(model, val, args.chunk, args.batch_chunks * 2, device, pos_weight, amp).items()})
        score = record.get('val_loss', record['train_loss'])
        state = {'model': raw_model.state_dict(), 'config': config, 'record': record}
        torch.save(state, out / 'last.pt')
        if score < best:
            best = score
            torch.save(state, out / 'best.pt')
        log(f'ÉPOCA {epoch + 1}: ' + ' | '.join(f'{k} {v:.3f}' for k, v in record.items() if k not in ('epoch', 'step')), **record)
        if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
            log('Parada por límite de tiempo.')
            break
    log(f'FIN: mejor pérdida {best:.3f} en {(time.time() - started) / 60:.1f} min -> {out / "best.pt"}')


if __name__ == '__main__':
    main()
