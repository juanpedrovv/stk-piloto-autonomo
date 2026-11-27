"""Detecta fallos y aciertos de una carrera a partir de la telemetría.

Las reglas salen de los archivos del propio juego (data/kart_characteristics.xml del motor 1.5):
  - Velocidad máxima normal: 25 m/s x 0.92 en dificultad 2 = 23 m/s (karts pesados +5 %, ligeros -5 %).
  - Derrape: mantenerlo >= 1.0 s da +4.5 m/s durante 3 s; >= 3.0 s da +6.5 m/s durante 4 s. Exige ir a >= 10 m/s.
  - Nitro: sube el tope +5 m/s; gasta 1 unidad/s; lata pequeña = 1, grande = 3, máximo 20.
  - Salida: acelerar en los primeros 0.3 s tras el GO da un impulso de 8; antes de 0.5 s, de 4.
    Acelerar ANTES del GO se penaliza con 1 s sin poder arrancar.
  - Rescate: 1.2 s parado y el kart reaparece más atrás.
  - Objetos que te frenan: yunque (2 s al 20 % de velocidad), paracaídas (~3 s), chicle (1 s al 30 %),
    explosión de tarta/bola (1.5 s), bomba.
"""
from __future__ import annotations
import numpy as np
from .telemetry import column, action

RULES = dict(
    v_normal=23.0,          # tope sin impulsos en dificultad 2
    boost_speed=24.6,       # por encima de esto hay algún impulso activo (derrape, nitro, zipper, rebufo)
    offroad_min_s=0.2,
    stuck_speed=3.0, stuck_grace_s=2.0,
    teleport_m=3.0,         # un salto de posición así en un tick solo ocurre en un rescate
    drop_window_s=0.25, drop_min_speed=10.0, drop_frac=0.35, drop_abs=6.0,
    backwards_min_s=0.5,
    skid_bonus_s=(1.0, 3.0),
    start_boost_s=(0.3, 0.5),
    nitro_waste_frac=0.75,  # usar nitro por debajo del 75 % del tope casi no aporta
    segment_m=25.0,
)
BAD_ATTACHMENTS = ('PARACHUTE', 'ANVIL', 'BOMB')


def _runs(mask):
    """Tramos consecutivos True -> lista de (inicio, fin_exclusivo)."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _merge(indices, gap):
    out = []
    for i in indices:
        if not out or i - out[-1] > gap:
            out.append(int(i))
    return out


def analyze(tel, names=None, reference=None, rules=None):
    R = {**RULES, **(rules or {})}
    hz = tel['meta']['hz']
    dt = 1.0 / hz
    n = len(tel['data'])
    od, speed = column(tel, 'overall_distance'), column(tel, 'speed')
    finished = column(tel, 'finished') > 0.5
    racing = (tel['phase'] == 2) & ~finished
    events = []
    if n < 3 or not racing.any():
        return {'metrics': {'valid': False}, 'events': [], 'segments': []}
    go = int(np.flatnonzero(racing)[0])
    last = int(np.flatnonzero(racing)[-1])
    t = (np.arange(n) - go) * dt                       # segundos desde el GO
    on_road = column(tel, 'on_road') > 0.5
    jumping = column(tel, 'jumping') > 0.5
    xyz = tel['data'][:, [tel_index('x'), tel_index('y'), tel_index('z')]]
    step = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1)]
    has_actions = bool(np.isfinite(tel['actions']).all()) and len(tel['actions']) == n

    # --- Rescates: el kart se teletransporta ---
    rescues = _merge(np.flatnonzero(racing & (step > R['teleport_m'])), int(2 * hz))
    in_rescue = np.zeros(n, bool)
    for i in rescues:
        in_rescue[max(0, i - int(0.8 * hz)):min(n, i + int(1.0 * hz))] = True
        events.append((float(t[i]), 'rescate', 'reaparece más atrás; ~1.2 s parado'))

    # --- Fuera de pista ---
    off = racing & ~on_road & ~jumping & ~in_rescue
    off_runs = [(a, b) for a, b in _runs(off) if (b - a) * dt >= R['offroad_min_s']]
    for a, b in off_runs:
        events.append((float(t[a]), 'fuera_de_pista', f'{(b - a) * dt:.1f} s'))

    # --- Atascado / casi parado ---
    stuck = racing & (t > R['stuck_grace_s']) & (speed < R['stuck_speed']) & ~in_rescue
    for a, b in _runs(stuck):
        if (b - a) * dt >= 1.0:
            events.append((float(t[a]), 'atascado', f'{(b - a) * dt:.1f} s casi parado'))

    # --- Objetos que te golpean ---
    att = column(tel, 'attachment_type').astype(int)
    att_names = (names or {}).get('attachment', {})
    bad_codes = {int(c) for c, name in att_names.items() if name in BAD_ATTACHMENTS}
    bad_att = np.isin(att, list(bad_codes)) if bad_codes else np.zeros(n, bool)
    hits = {}
    for a, b in _runs(bad_att & racing):
        name = att_names.get(int(att[a]), att_names.get(str(int(att[a])), str(att[a])))
        hits[name] = hits.get(name, 0) + 1
        events.append((float(t[a]), 'golpe_objeto', f'{name} durante {(b - a) * dt:.1f} s'))

    # --- Pérdidas bruscas de velocidad (choques) ---
    w = max(1, int(R['drop_window_s'] * hz))
    prev = np.r_[np.full(w, speed[0]), speed[:-w]]
    drop = prev - speed
    brake = action(tel, 'brake') > 0.5 if has_actions else np.zeros(n, bool)
    braked = np.convolve(brake.astype(float), np.ones(w + 1), 'full')[:n] > 0
    sharp = (racing & (prev > R['drop_min_speed']) & (drop > np.maximum(R['drop_abs'], R['drop_frac'] * prev))
             & ~braked & ~in_rescue)
    crashes = {'choque': 0, 'fuera_de_pista': 0, 'objeto': 0}
    for i in _merge(np.flatnonzero(sharp), int(1.0 * hz)):
        lo = max(0, i - w)
        cause = ('objeto' if bad_att[lo:i + 1].any() else
                 'fuera_de_pista' if (~on_road[lo:i + 1]).any() else 'choque')
        crashes[cause] += 1
        if cause == 'choque':
            events.append((float(t[i]), 'choque', f'de {prev[i]:.0f} a {speed[i]:.0f} m/s'))

    # --- Marcha atrás / sentido contrario ---
    dprog = np.r_[0.0, np.diff(od)]
    back = racing & (dprog < -0.02) & ~in_rescue & (step < R['teleport_m'])
    back_runs = [(a, b) for a, b in _runs(back) if (b - a) * dt >= R['backwards_min_s']]
    for a, b in back_runs:
        events.append((float(t[a]), 'sentido_contrario', f'{(b - a) * dt:.1f} s retrocediendo'))

    # --- Aciertos: derrapes con premio, impulsos, nitro, objetos, adelantamientos ---
    skid = racing & (column(tel, 'skid_factor') > 1.001)
    # El factor de derrape tarda ~0.12 s en volver a 1 tras soltar la tecla: se descuenta.
    skid_d = [max((b - a) * dt - 0.12, 0.0) for a, b in _runs(skid)]
    lvl1 = sum(R['skid_bonus_s'][0] <= d < R['skid_bonus_s'][1] for d in skid_d)
    lvl2 = sum(d >= R['skid_bonus_s'][1] for d in skid_d)
    short = sum(0.15 <= d < R['skid_bonus_s'][0] for d in skid_d)
    boosted = racing & (speed > R['boost_speed'])

    energy = column(tel, 'energy')
    de = np.r_[0.0, np.diff(energy)]
    nitro_collected = float(de[racing & (de > 0)].sum())
    nitro_used = float(-de[racing & (de < 0)].sum())
    nitro_on_s = nitro_waste_s = None
    if has_actions:
        nitro_a = racing & (action(tel, 'nitro') > 0.5)
        nitro_on_s = float(nitro_a.sum() * dt)
        nitro_waste_s = float((nitro_a & ((energy <= 0) | (speed < R['nitro_waste_frac'] * R['v_normal']))).sum() * dt)

    pu = column(tel, 'powerup_num')
    dpu = np.r_[0.0, np.diff(pu)]
    item_pickups = int((racing & (dpu > 0) & (np.r_[0.0, pu[:-1]] == 0)).sum())
    item_uses = int((racing & (dpu < 0)).sum())

    pos = column(tel, 'position').astype(int)
    dpos = np.r_[0, np.diff(pos)]
    overtakes = int(-dpos[racing & (dpos < 0)].sum())
    places_lost = int(dpos[racing & (dpos > 0)].sum())

    # --- Salida ---
    start = {}
    if has_actions:
        acc = action(tel, 'acceleration')
        pressed = np.flatnonzero((np.arange(n) >= go) & (acc > 0.5))
        start['reaccion_s'] = float(t[pressed[0]]) if len(pressed) else None
        start['en_falso'] = bool(((tel['phase'] == 1) & (acc > 0)).any())
        r = start['reaccion_s']
        start['turbo'] = (0 if r is None or start['en_falso'] else
                          2 if r <= R['start_boost_s'][0] else 1 if r <= R['start_boost_s'][1] else 0)
    else:
        moved = np.flatnonzero((np.arange(n) >= go) & (speed > 0.5))
        start['reaccion_s'] = float(t[moved[0]]) if len(moved) else None

    # --- Resultado ---
    race_s = float(racing.sum() * dt)
    # Antes de cruzar la salida el juego reporta distancias muy negativas (-longitud de pista): se ignoran.
    od_valid = od[racing][od[racing] > -100.0]
    progress = float(od[last] - od_valid[0]) if len(od_valid) else 0.0
    did_finish = bool(finished.any())
    metrics = {
        'valid': True,
        'termino': did_finish,
        'tiempo_s': race_s,
        'posicion_final': int(pos[last]),
        'posicion_salida': int(pos[go]),
        'mejor_posicion': int(pos[racing].min()),
        'avance_m': progress,
        'velocidad_media': progress / max(race_s, 1e-6),
        'vueltas': int(column(tel, 'finished_laps')[last]),
        # fallos
        'fuera_pista_s': float(off.sum() * dt), 'fuera_pista_veces': len(off_runs),
        'atascado_s': float(stuck.sum() * dt),
        'rescates': len(rescues),
        'choques': crashes['choque'], 'frenazos_fuera_pista': crashes['fuera_de_pista'],
        'frenazos_por_objeto': crashes['objeto'],
        'sentido_contrario_s': float(sum(b - a for a, b in back_runs) * dt),
        'golpes_objeto': int(sum(hits.values())), 'golpes_detalle': hits,
        'nitro_desperdiciado_s': nitro_waste_s,
        'derrapes_sin_premio': int(short),
        'puestos_perdidos': places_lost,
        # aciertos
        'derrapes_nivel1': int(lvl1), 'derrapes_nivel2': int(lvl2), 'derrape_s': float(skid.sum() * dt),
        'con_impulso_s': float(boosted.sum() * dt), 'con_impulso_frac': float(boosted.sum() / max(racing.sum(), 1)),
        'velocidad_max': float(speed[racing].max()),
        'nitro_recogido': nitro_collected, 'nitro_usado': nitro_used, 'nitro_pulsado_s': nitro_on_s,
        'objetos_recogidos': item_pickups, 'objetos_usados': item_uses,
        'adelantamientos': overtakes,
        **{'salida_' + k: v for k, v in start.items()},
    }

    # --- Tiempo por tramo de pista y pérdida frente a la referencia ---
    seg = R['segment_m']
    top = float(od[racing].max())
    edges = np.arange(0.0, max(top, 0.0), seg)
    odr = np.maximum.accumulate(np.where(racing, od, -np.inf))
    cross = np.searchsorted(odr, edges, side='left')
    cross_t = t[np.minimum(cross, n - 1)]
    seg_times = np.diff(cross_t)
    segments = [{'desde_m': float(edges[i]), 'tiempo_s': float(seg_times[i])} for i in range(len(seg_times))]
    if reference is not None and len(seg_times):
        ref = np.asarray(reference, float)
        m = min(len(ref), len(seg_times))
        loss = seg_times[:m] - ref[:m]
        for i in range(m):
            segments[i]['referencia_s'] = float(ref[i])
            segments[i]['perdida_s'] = float(loss[i])
        # Solo es comparable si terminó: si no, apenas recorrió unos tramos y la suma engaña.
        metrics['tiempo_perdido_vs_ref_s'] = float(loss.sum()) if did_finish else None
        metrics['tramos_comparados'] = int(m)
        metrics['pista_recorrida_frac'] = float(min(len(seg_times) / max(len(ref), 1), 1.0))
        worst = np.argsort(-loss)[:5]
        metrics['peores_tramos'] = [{'desde_m': float(edges[i]), 'perdida_s': float(loss[i])}
                                    for i in worst if loss[i] > 0.3]
    events.sort(key=lambda e: e[0])
    return {'metrics': metrics, 'events': [{'t': round(a, 2), 'tipo': b, 'detalle': c} for a, b, c in events],
            'segments': segments}


def tel_index(name):
    from .telemetry import COLS
    return COLS.index(name)


def lead_in_mask(tel, before_s=1.5, rules=None, pushes=()):
    """Marca (por tick) los instantes JUSTO ANTES de un fallo de conducción del piloto grabado.

    Son las decisiones que llevaron a salirse, chocar, atascarse o necesitar rescate: no se deben
    copiar. Lo que hace DESPUÉS del fallo (volver a la pista) sí se conserva: enseña a recuperarse.
    Los golpes de objetos no cuentan: no son culpa de cómo conducía.
    """
    R = {**RULES, **(rules or {})}
    hz = tel['meta']['hz']
    n = len(tel['data'])
    mask = np.zeros(n, bool)
    speed = column(tel, 'speed')
    racing = (tel['phase'] == 2) & ~(column(tel, 'finished') > 0.5)
    if n < 3 or not racing.any():
        return mask
    go = int(np.flatnonzero(racing)[0])
    on_road = column(tel, 'on_road') > 0.5
    jumping = column(tel, 'jumping') > 0.5
    xyz = tel['data'][:, [tel_index('x'), tel_index('y'), tel_index('z')]]
    step = np.r_[0.0, np.linalg.norm(np.diff(xyz, axis=0), axis=1)]
    onsets = list(_merge(np.flatnonzero(racing & (step > R['teleport_m'])), int(2 * hz)))
    in_rescue = np.zeros(n, bool)
    for i in onsets:
        in_rescue[max(0, i - int(0.8 * hz)):min(n, i + int(1.0 * hz))] = True
    off = racing & ~on_road & ~jumping & ~in_rescue
    onsets += [a for a, b in _runs(off) if (b - a) / hz >= R['offroad_min_s']]
    t_ok = np.arange(n) > go + int(R['stuck_grace_s'] * hz)
    onsets += [a for a, b in _runs(racing & t_ok & (speed < R['stuck_speed']) & ~in_rescue) if (b - a) / hz >= 1.0]
    w = max(1, int(R['drop_window_s'] * hz))
    prev = np.r_[np.full(w, speed[0]), speed[:-w]]
    att = column(tel, 'attachment_type')
    calm = att == np.bincount(att.astype(int)).argmax()        # sin objeto encima (el valor más común)
    sharp = racing & (prev > R['drop_min_speed']) & ((prev - speed) > np.maximum(R['drop_abs'], R['drop_frac'] * prev)) \
        & calm & ~in_rescue
    onsets += _merge(np.flatnonzero(sharp), int(1.0 * hz))
    k = int(before_s * hz)
    pushes = np.asarray(pushes, int)
    for i in onsets:
        # Si el fallo viene de un empujón artificial (grabaciones 'push'), no es culpa de lo que hacía antes.
        recent = pushes[(pushes <= i) & (pushes > i - int(2.5 * hz))]
        lo = int(recent.max()) if len(recent) else max(0, int(i) - k)
        mask[lo:int(i) + 1] = True
    for i in pushes:                       # la cámara tarda un instante en recolocarse tras el empujón
        mask[int(i):int(i) + int(0.3 * hz)] = True
    return mask


def segment_times(tel, segment_m=RULES['segment_m']):
    """Tiempos por tramo (para construir la referencia a partir de pilotos rápidos)."""
    out = analyze(tel, rules={'segment_m': segment_m})
    return [s['tiempo_s'] for s in out['segments']]
