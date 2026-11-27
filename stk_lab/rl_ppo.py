r"""Fase de refuerzo (PPO): el piloto practica solo y se premia que avance rápido.

Parte del mejor piloto por imitación y lo afina con aprendizaje por refuerzo:
  - Premio: metros avanzados en la pista; +0,5 por cada adelantamiento, −0,5 por cada puesto perdido;
    castigo pequeño por ir fuera de pista; premio final según el puesto de llegada.
  - Para no "olvidar" lo aprendido por imitación, se penaliza alejarse del piloto original (KL).
  - Estable y barato: la parte que "ve" (ResNet) queda congelada; se afinan las capas que deciden.
    Así cada actualización usa las características ya calculadas durante la práctica.
  - Crítico asimétrico: el que estima "qué tan buena es la situación" usa datos internos del juego
    (solo existe al entrenar); el piloto sigue viendo solo la imagen.

Uso (Kaggle, con GPU):
  {PY} -m stk_lab.rl_ppo --init /tmp/init.pt --out /kaggle/working/rl --minutes 300 --envs 4
Prueba local mínima:
  .venv\Scripts\python.exe -m stk_lab.rl_ppo --init agents/piloto/weights/model.pt --out runs/rl_smoke --minutes 3 --envs 2 --horizon 32
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'agents' / 'piloto'))
import pilot_model as PM  # noqa: E402
from . import telemetry, trackgeo  # noqa: E402
from .record_drive import node_features  # noqa: E402

POLICY_TICKS = 2
LEARN_BUTTONS = ('acceleration', 'brake', 'nitro', 'drift', 'fire')       # 'rescue' lo pone el entorno
BUTTON_IDX = [PM.BUTTONS.index(b) for b in LEARN_BUTTONS]
CRITIC_DIM = 17


def all_tracks():
    return [p.stem for p in sorted((ROOT / 'refs').glob('*.json')) if p.stem != 'mines']


class RaceEnv:
    """Una carrera de 1 vuelta contra 7 bots; el piloto decide cada 2 ticks (30 veces por segundo)."""

    def __init__(self, rng, laps=1, max_seconds=160.0):
        self.rng, self.laps, self.max_seconds = rng, laps, max_seconds
        self.engine = None
        self.tracks = all_tracks()

    def reset(self):
        from stk_agent.config import RaceSettings, Participant
        from stk_agent.engine import Engine
        track = str(self.rng.choice(self.tracks))
        self.slot = int(self.rng.integers(8))
        s = RaceSettings(track=track, laps=self.laps, num_karts=8, difficulty=2, seed=int(self.rng.integers(1, 2**30)),
                         player_slot=self.slot, kart='tux', max_seconds=self.max_seconds)
        if self.engine is None:
            self.engine = Engine(s)
        start = self.engine.reset([Participant('agent', self.slot)], s)
        self.track = track
        self.geo = trackgeo.TrackGeo(start['track'])
        self.snap = start['snapshot']
        self.history = deque(maxlen=(PM.FRAME_GAP_TICKS // POLICY_TICKS) * (PM.FRAMES - 1) + 1)
        k = telemetry.kart_row(self.snap['state'], self.slot)
        self.prev_od, self.prev_pos = None, int(k['position'])
        self.slow_ticks, self.race_ticks = 0, 0
        self.ep_return, self.ep_steps = 0.0, 0
        return self.snap

    def critic_features(self):
        k = telemetry.kart_row(self.snap['state'], self.slot)
        nf = node_features(self.geo, k)
        nf[2:] = nf[2:] / 25.0
        pu = k.get('powerup') or {}
        extra = [float(k['speed']) / 25.0, float(bool(k['is_on_road'])), float(k['position']) / 8.0,
                 float(k['energy']) / 20.0, float((pu.get('num') or 0) > 0),
                 float(k['distance_down_track']) / max(self.geo.length, 1.0),
                 float(self.snap['state'].get('phase') in telemetry.RACING_PHASES)]
        return np.concatenate([nf, np.asarray(extra, np.float32)]).astype(np.float32)

    # --- paso en dos mitades para poder repartir el trabajo entre varios simuladores a la vez ---
    def send(self, action, render):
        self.engine.conn.send(('step', {'actions': {'agent': action}, 'render': render}))

    def recv(self):
        self.snap = self.engine._receive(self.engine.timeout)
        return self.snap

    def reward_and_done(self):
        st = self.snap['state']
        k = telemetry.kart_row(st, self.slot)
        racing = st.get('phase') in telemetry.RACING_PHASES
        od, pos = float(k['overall_distance']), int(k['position'])
        r = 0.0
        if racing and od > -50:
            if self.prev_od is not None:
                r += float(np.clip(od - self.prev_od, -10.0, 3.0)) / 10.0
            self.prev_od = od
            r += 0.5 * (self.prev_pos - pos)
            if not k['is_on_road'] and not k['jumping']:
                r -= 0.01
        self.prev_pos = pos
        finished = bool(k['has_finished_race'])
        if finished:
            r += 0.5 * (9 - pos)
        done = finished or self.snap['sim_time'] >= self.max_seconds or not self.snap['running']
        # atascado (datos internos, solo al entrenar): se pide rescate como hace el agente con su heurística
        if racing:
            self.race_ticks += POLICY_TICKS
            self.slow_ticks = self.slow_ticks + POLICY_TICKS if float(k['speed']) < 2.0 else 0
        self.ep_return += r
        self.ep_steps += 1
        return r, done, {'finished': finished, 'position': pos, 'track': self.track,
                         'progress_mps': max(od, 0.0) / max(self.race_ticks / 60.0, 1e-3)}

    def wants_rescue(self):
        if self.race_ticks > 120 and self.slow_ticks > 180:
            self.slow_ticks = 0
            return True
        return False


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(CRITIC_DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Head(nn.Module):
    """Lo que se afina: trunk + volante + botones (copiados del piloto de partida)."""

    def __init__(self, model):
        super().__init__()
        self.trunk = copy.deepcopy(model.trunk)
        self.steer = copy.deepcopy(model.steer)
        self.buttons = copy.deepcopy(model.buttons)
        self.style_vec = nn.Parameter(model.style.weight[1].detach().clone(), requires_grad=False)

    def forward(self, h):
        z = self.trunk(torch.cat([h, self.style_vec.expand(h.shape[0], -1)], 1))
        return self.steer(z), self.buttons(z)[:, BUTTON_IDX]


def dist_stats(steer_logits, btn_logits, steer_idx=None, btn=None):
    """log-prob de la acción (si se da), entropía, y las distribuciones (para la KL)."""
    lp_s = steer_logits.log_softmax(-1)
    out = {'lp_s': lp_s}
    if steer_idx is not None:
        lp = lp_s.gather(1, steer_idx[:, None]).squeeze(1)
        lp = lp + (-F.binary_cross_entropy_with_logits(btn_logits, btn, reduction='none')).sum(-1)
        out['logp'] = lp
    p_b = btn_logits.sigmoid()
    ent = -(lp_s.exp() * lp_s).sum(-1)
    ent = ent + F.binary_cross_entropy_with_logits(btn_logits, p_b, reduction='none').sum(-1)
    out['entropy'] = ent
    return out


def kl(new_s, new_b, ref_s, ref_b):
    lp, lq = new_s.log_softmax(-1), ref_s.log_softmax(-1)
    k = (lp.exp() * (lp - lq)).sum(-1)
    p, q = new_b.sigmoid().clamp(1e-5, 1 - 1e-5), ref_b.sigmoid().clamp(1e-5, 1 - 1e-5)
    k = k + (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).sum(-1)
    return k


def save_checkpoint(base_state, head, path, record):
    state = copy.deepcopy(base_state)
    sd = state['model']
    for name, mod in (('trunk', head.trunk), ('steer', head.steer), ('buttons', head.buttons)):
        for k, v in mod.state_dict().items():
            sd[f'{name}.{k}'] = v.detach().cpu().to(sd[f'{name}.{k}'].dtype)
    state['record'] = record
    torch.save(state, path)


def main(argv=None):
    p = argparse.ArgumentParser(description='Afinado por refuerzo (PPO) del piloto')
    p.add_argument('--init', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--minutes', type=float, default=300)
    p.add_argument('--envs', type=int, default=4)
    p.add_argument('--horizon', type=int, default=256)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--critic-lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=0.995)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--clip', type=float, default=0.2)
    p.add_argument('--kl-coef', type=float, default=0.05)
    p.add_argument('--ent-coef', type=float, default=0.001)
    p.add_argument('--save-every', type=float, default=45, help='minutos entre copias del piloto')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / 'log.jsonl').open('a', encoding='utf-8')

    base_state = torch.load(args.init, map_location='cpu', weights_only=False)
    model = PM.PilotNet(base_state['config']['backbone'], pretrained=False)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in base_state['model'].items()})
    model.to(dev).eval()
    backbone = model.backbone
    if dev.type == 'cuda':
        backbone.half()
    for q in backbone.parameters():
        q.requires_grad_(False)
    head = Head(model).to(dev).eval()          # sin dropout: misma política al practicar y al actualizar
    ref = copy.deepcopy(head).eval()
    for q in ref.parameters():
        q.requires_grad_(False)
    critic = Critic().to(dev)
    opt = torch.optim.Adam([q for q in head.parameters() if q.requires_grad], lr=args.lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)
    centers = PM.steer_centers(dev)
    mean, std = model.mean.to(dev), model.std.to(dev)
    gap = PM.FRAME_GAP_TICKS // POLICY_TICKS

    envs = [RaceEnv(np.random.default_rng(args.seed * 100 + i)) for i in range(args.envs)]
    for e in envs:
        e.reset()

    def features():
        xs = []
        for e in envs:
            if e.snap.get('rgb'):
                f = PM.downscale2(torch.from_numpy(np.ascontiguousarray(e.snap['rgb']['agent'])).to(dev).permute(2, 0, 1))
                e.history.append(f)
            h = list(e.history)
            xs.append(torch.cat([h[max(len(h) - 1 - k * gap, 0)] for k in range(PM.FRAMES)], 0))
        x = torch.stack(xs)
        with torch.no_grad():
            x = ((x - mean) / std).to(next(backbone.parameters()).dtype)
            return backbone(x).float()

    def cfeat():
        return torch.from_numpy(np.stack([e.critic_features() for e in envs])).to(dev)

    started = time.time()
    last_save = started
    n_upd, total_steps = 0, 0
    finished_eps = deque(maxlen=100)
    T, N = args.horizon, args.envs
    h_now, c_now = features(), cfeat()
    while (time.time() - started) / 60 < args.minutes:
        buf = {k: [] for k in ('h', 'c', 'sidx', 'btn', 'logp', 'v', 'r', 'd')}
        t0 = time.time()
        for _ in range(T):
            with torch.no_grad():
                s_log, b_log = head(h_now)
                sidx = torch.distributions.Categorical(logits=s_log).sample()
                btn = torch.bernoulli(b_log.sigmoid())
                logp = dist_stats(s_log, b_log, sidx, btn)['logp']
                v = critic(c_now)
            steer = centers[sidx].tolist()
            bl = btn.bool().tolist()
            for i, e in enumerate(envs):
                a = dict(zip(LEARN_BUTTONS, bl[i]))
                act = dict(steer=float(steer[i]), acceleration=1.0 if a['acceleration'] else 0.0, brake=a['brake'],
                           nitro=a['nitro'], drift=a['drift'], fire=a['fire'], rescue=e.wants_rescue())
                e.pending = act
                e.send(act, render=False)
            for e in envs:
                e.recv()
            for e in envs:
                e.send(e.pending, render=True)
            for e in envs:
                e.recv()
            rewards, dones = [], []
            for e in envs:
                r, d, info = e.reward_and_done()
                rewards.append(r)
                dones.append(d)
                if d:
                    finished_eps.append({'ret': e.ep_return, **info})
                    e.reset()
            for k, val in (('h', h_now), ('c', c_now), ('sidx', sidx), ('btn', btn), ('logp', logp), ('v', v)):
                buf[k].append(val)
            buf['r'].append(torch.tensor(rewards, device=dev))
            buf['d'].append(torch.tensor(dones, device=dev, dtype=torch.float32))
            h_now, c_now = features(), cfeat()
        total_steps += T * N
        rollout_s = time.time() - t0
        # --- ventaja (GAE) ---
        with torch.no_grad():
            v_last = critic(c_now)
        V = torch.stack(buf['v'])
        R = torch.stack(buf['r'])
        Dn = torch.stack(buf['d'])
        adv = torch.zeros_like(R)
        gae = torch.zeros(N, device=dev)
        for t in reversed(range(T)):
            nv = v_last if t == T - 1 else V[t + 1]
            delta = R[t] + args.gamma * nv * (1 - Dn[t]) - V[t]
            gae = delta + args.gamma * args.lam * (1 - Dn[t]) * gae
            adv[t] = gae
        ret = adv + V
        flat = lambda x: x.reshape(T * N, *x.shape[2:])
        Hh, Cc = flat(torch.stack(buf['h'])), flat(torch.stack(buf['c']))
        Si, Bt, LP = flat(torch.stack(buf['sidx'])), flat(torch.stack(buf['btn'])), flat(torch.stack(buf['logp']))
        A, RET = flat(adv), flat(ret)
        A = (A - A.mean()) / (A.std() + 1e-8)
        stats = {'pg': 0.0, 'kl_ref': 0.0, 'ent': 0.0, 'vloss': 0.0, 'clipfrac': 0.0, 'n': 0}
        for _ in range(args.epochs):
            perm = torch.randperm(T * N, device=dev)
            for i in range(0, T * N, args.minibatch):
                j = perm[i:i + args.minibatch]
                s_log, b_log = head(Hh[j])
                ds = dist_stats(s_log, b_log, Si[j], Bt[j])
                ratio = (ds['logp'] - LP[j]).exp()
                pg = -torch.min(ratio * A[j], ratio.clamp(1 - args.clip, 1 + args.clip) * A[j]).mean()
                with torch.no_grad():
                    rs, rb = ref(Hh[j])
                k_ref = kl(s_log, b_log, rs, rb).mean()
                loss = pg + args.kl_coef * k_ref - args.ent_coef * ds['entropy'].mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), 0.5)
                opt.step()
                vloss = F.smooth_l1_loss(critic(Cc[j]), RET[j])
                opt_c.zero_grad()
                vloss.backward()
                opt_c.step()
                stats['pg'] += float(pg)
                stats['kl_ref'] += float(k_ref)
                stats['ent'] += float(ds['entropy'].mean())
                stats['vloss'] += float(vloss)
                stats['clipfrac'] += float(((ratio - 1).abs() > args.clip).float().mean())
                stats['n'] += 1
        n_upd += 1
        n = max(stats.pop('n'), 1)
        rec = {k: v / n for k, v in stats.items()}
        eps = list(finished_eps)
        rec.update(update=n_upd, steps=total_steps, minutes=round((time.time() - started) / 60, 1),
                   steps_per_s=round(T * N / max(rollout_s, 1e-6), 1), reward_mean=float(R.mean()),
                   episodes=len(eps),
                   ep_return=float(np.mean([x['ret'] for x in eps])) if eps else None,
                   ep_position=float(np.mean([x['position'] for x in eps])) if eps else None,
                   ep_finished=float(np.mean([x['finished'] for x in eps])) if eps else None,
                   ep_speed=float(np.mean([x['progress_mps'] for x in eps])) if eps else None)
        logf.write(json.dumps(rec) + '\n')
        logf.flush()
        if n_upd % 5 == 1:
            print(f"act {n_upd} | {rec['minutes']} min | {rec['steps_per_s']} pasos/s | carreras {len(eps)} | "
                  f"puesto {rec['ep_position']} | vel {rec['ep_speed']} | KL {rec['kl_ref']:.3f} | "
                  f"ent {rec['ent']:.2f} | vloss {rec['vloss']:.3f}", flush=True)
        if (time.time() - last_save) / 60 >= args.save_every:
            last_save = time.time()
            save_checkpoint(base_state, head, out / f'rl_{int(rec["minutes"]):04d}min.pt', rec)
    save_checkpoint(base_state, head, out / 'last.pt', {'updates': n_upd, 'steps': total_steps})
    for e in envs:
        e.engine.close()
    print(f'FIN: {n_upd} actualizaciones, {total_steps} pasos, {(time.time() - started) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
