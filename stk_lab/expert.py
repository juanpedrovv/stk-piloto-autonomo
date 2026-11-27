"""El instructor: un conductor programado que usa información privilegiada del simulador.

Conoce la geometría exacta de la pista y la posición del kart, así que ante la misma situación
responde siempre lo mismo (a diferencia de los bots del juego, que conducen a volantazos).
SOLO se usa para entrenar: el piloto final aprende a imitarlo viendo únicamente la imagen.

Idea: mirar un punto del centro de la pista unos metros por delante ("punto de mira") y girar
hacia él; derrapar si la curva es cerrada; frenar si es demasiado cerrada para la velocidad;
usar nitro en recta.
"""
from __future__ import annotations
import numpy as np

DEFAULT = dict(
    look_base=6.0,        # metros de mira con el kart parado
    look_gain=0.55,       # metros de mira adicionales por cada m/s de velocidad
    steer_full=0.30,      # ángulo (rad) al punto de mira que ya pide volante a tope
    drift_on=0.34,        # ángulo a partir del cual derrapa
    drift_speed=12.0,     # velocidad mínima para derrapar (el juego exige 10)
    drift_off=0.15,       # ya derrapando, sigue hasta que el ángulo baje de esto (así llega al premio de 1 s)
    far_look=2.2,         # una segunda mira más lejana (x veces la primera) para anticipar la curva
    far_weight=0.25,      # cuánto pesa esa mira lejana en el volante
    brake_angle=0.95,     # ángulo a partir del cual frena...
    brake_speed=17.0,     # ...si además va más rápido que esto
    nitro_angle=0.12,     # usa nitro solo si va casi recto
    nitro_speed=17.0,     # y ya lanzado
    rescue_after=2.0,     # segundos casi parado antes de pedir rescate
    fire_angle=0.20,      # usa el objeto que lleve en cuanto va razonablemente recto
    avoid_margin=1.7,     # metros de distancia lateral a plátanos y chicles
    grab_reach=2.5,       # se desvía hasta estos metros para coger nitro o una caja
    item_far=28.0,        # solo considera objetos hasta esta distancia por delante
    recover_lateral=1.15, # fuera de la pista (desvío > esto): mira corta y sin derrape para volver
    pass_margin=0.0,      # adelantar: distancia lateral (m) que deja al kart que tiene delante (0 = no esquiva karts)
    pass_far=22.0,        # solo considera karts hasta esta distancia por delante
    pass_gain=1.5,        # fuerza del desvío para adelantar
    apex=0.0,             # línea de carrera: fracción del medio ancho que se corta hacia el interior de la curva
    turn_full=0.6,        # giro de la pista (rad, de aquí a la mira lejana) que ya pide el corte máximo
    edge_margin=1.3,      # metros que se dejan al borde al cortar la curva
    skid_hold=0.0,        # si empezó un derrape, lo mantiene al menos estos segundos (premio a partir de 1.0 s)
    snake=0.0,            # 1 = derrapar en zigzag en las rectas para encadenar premios de velocidad
    snake_angle=0.10,     # solo si la pista va así de recta por delante
    snake_speed=20.0,     # y ya va lanzado
    snake_steer=0.45,     # volantazo inicial que fija el sentido del derrape
    snake_gap=0.6,        # segundos entre un derrape en zigzag y el siguiente
)


BAD_ITEMS = (1, 4)            # plátano, chicle
NITRO_ITEMS = (2, 3)
BOX_ITEMS = (0,)
ITEM_SLOTS = 8


def near_items(items, k, slots=ITEM_SLOTS, max_ahead=45.0, max_side=10.0):
    """Objetos de la pista que el kart tiene delante, en su propio sistema de referencia.
    Devuelve una matriz (slots, 3): tipo, metros a la derecha, metros por delante; tipo -1 = vacío."""
    out = np.full((slots, 3), -1.0, np.float32)
    if not items:
        return out
    loc = np.asarray(k['location'], np.float64)
    f = np.asarray(k['front'], np.float64) - loc
    fwd = np.array([f[0], f[2]])
    n = np.linalg.norm(fwd)
    fwd = fwd / n if n > 1e-6 else np.array([0.0, 1.0])
    right = np.array([fwd[1], -fwd[0]])
    pos = np.asarray([i['location'] for i in items], np.float64)
    d = pos[:, [0, 2]] - np.array([loc[0], loc[2]])
    z, x = d @ fwd, d @ right
    ok = (z > 1.0) & (z < max_ahead) & (np.abs(x) < max_side) & (np.abs(pos[:, 1] - loc[1]) < 4.0)
    idx = np.flatnonzero(ok)
    idx = idx[np.argsort(z[idx])][:slots]
    for j, i in enumerate(idx):
        out[j] = (float(items[i]['type']), float(x[i]), float(z[i]))
    return out


KART_SLOTS = 4


def near_karts(karts, k, slots=KART_SLOTS, max_ahead=30.0, max_side=8.0):
    """Otros karts que el kart tiene delante, en su sistema de referencia.
    Matriz (slots, 3): metros a la derecha, metros por delante, velocidad; filas vacías = (0, -1, 0)."""
    out = np.zeros((slots, 3), np.float32)
    out[:, 1] = -1.0
    loc = np.asarray(k['location'], np.float64)
    f = np.asarray(k['front'], np.float64) - loc
    fwd = np.array([f[0], f[2]])
    n = np.linalg.norm(fwd)
    fwd = fwd / n if n > 1e-6 else np.array([0.0, 1.0])
    right = np.array([fwd[1], -fwd[0]])
    rows = []
    for o in karts:
        if o['id'] == k['id'] or o.get('has_finished_race'):
            continue
        p = np.asarray(o['location'], np.float64)
        d = np.array([p[0] - loc[0], p[2] - loc[2]])
        z, x = float(d @ fwd), float(d @ right)
        if 0.5 < z < max_ahead and abs(x) < max_side and abs(p[1] - loc[1]) < 4.0:
            rows.append((x, z, float(o['speed'])))
    rows.sort(key=lambda r: r[1])
    for j, r in enumerate(rows[:slots]):
        out[j] = r
    return out


class Expert:
    def __init__(self, geo, params=None, reverse=False, hz=60):
        # En sentido inverso el juego ya entrega la pista invertida (tramos, distancias y sucesores):
        # se conduce exactamente igual que en sentido normal. Comprobado en 6 pistas el 2026-11-26.
        self.geo, self.reverse, self.hz = geo, False, hz
        self.p = {**DEFAULT, **(params or {})}
        self.slow_ticks = 0
        self.racing_ticks = 0
        self.skid_ticks = 0        # ticks seguidos derrapando
        self.snake_dir = 1.0
        self.snake_kick = 0        # ticks que quedan de volantazo inicial del zigzag
        self.snake_on = False
        self.since_skid = 10 ** 6  # ticks desde que terminó el último derrape

    def _point(self, loc, node, ddt, look):
        hit = None if self.reverse else self.geo.walk(node, loc, look)
        if hit is None:                         # sin mapa de tramos (o sentido inverso): por distancia
            hit = self.geo.center(ddt + (-1.0 if self.reverse else 1.0) * look)
            if self.reverse:
                hit = (hit[0], -hit[1], hit[2])
        return hit

    @staticmethod
    def _angle_to(point, loc, fwd, right):
        v = np.array([point[0] - loc[0], point[2] - loc[2]])
        return float(np.arctan2(np.dot(v, right), np.dot(v, fwd)))

    def _aim(self, loc, fwd, right, node, ddt, look):
        point, _, _ = self._point(loc, node, ddt, look)
        return self._angle_to(point, loc, fwd, right)

    def _item_offset(self, items, aim_x, aim_z, lateral, has_item, energy):
        """Corrección del rumbo (rad) para esquivar plátanos/chicles o pasar por nitro y cajas."""
        p = self.p
        dodge, grab = 0.0, None
        for typ, x, z in items:
            if typ < 0 or z < 2.5 or z > p['item_far']:
                continue
            path_x = aim_x * z / max(aim_z, 1e-3)        # por dónde pasaría el kart a esa distancia
            dx = float(x - path_x)
            if int(typ) in BAD_ITEMS:
                if abs(dx) < p['avoid_margin'] and dodge == 0.0:
                    side = -np.sign(dx) if abs(dx) > 0.2 else (-np.sign(lateral) or 1.0)   # hacia el centro
                    dodge = float(side * (p['avoid_margin'] - abs(dx)) / z) * 1.5
            elif grab is None and abs(dx) < p['grab_reach'] and z > 4.0:
                wanted = (int(typ) in NITRO_ITEMS and energy < 15.0) or (int(typ) in BOX_ITEMS and not has_item)
                if wanted:
                    grab = float(np.arctan2(x, z) - np.arctan2(aim_x, aim_z))
        return dodge if dodge != 0.0 else (grab or 0.0)

    def _pass_offset(self, karts, aim_x, aim_z, lateral, speed):
        """Corrección del rumbo (rad) para no chocar con el kart de delante y adelantarlo por el lado libre."""
        p = self.p
        for x, z, other_speed in karts:
            if z <= 0 or z > p['pass_far']:
                continue
            closing = speed - other_speed
            if closing < 0.5 and z > 4.0:          # va más rápido que nosotros: no estorba
                continue
            path_x = aim_x * z / max(aim_z, 1e-3)
            dx = float(x - path_x)
            if abs(dx) < p['pass_margin']:
                # lado libre: el contrario al kart; si está justo delante, hacia el centro de la pista
                side = -np.sign(dx) if abs(dx) > 0.3 else (-np.sign(lateral) or 1.0)
                return float(side * (p['pass_margin'] - abs(dx)) / max(z, 2.0)) * p['pass_gain']
        return 0.0

    def act(self, k, racing=True, items=None, karts=None):
        """k: fila del kart (stk_agent.backend.extract_world). Devuelve dict con los 7 controles."""
        act = dict(steer=0.0, acceleration=0.0, brake=False, nitro=False, drift=False, fire=False, rescue=False)
        if not racing:
            self.slow_ticks = self.racing_ticks = 0
            return act                      # antes del GO no se acelera (penaliza 1 s)
        p = self.p
        self.racing_ticks += 1
        loc = np.asarray(k['location'], np.float64)
        f = np.asarray(k['front'], np.float64) - loc
        fwd = np.array([f[0], f[2]])
        n = np.linalg.norm(fwd)
        fwd = fwd / n if n > 1e-6 else np.array([0.0, 1.0])
        right = np.array([fwd[1], -fwd[0]])
        speed = float(k['speed'])
        ddt = float(k['distance_down_track'])
        node = k.get('node')
        c, d, width = self._point(loc, node, ddt, 0.0)
        lateral = float(np.dot([loc[0] - c[0], loc[2] - c[2]], [d[1], -d[0]]) / max(width / 2.0, 1e-3))
        look = p['look_base'] + p['look_gain'] * max(speed, 0.0)
        off = abs(lateral) > p['recover_lateral'] or not k['is_on_road']
        near_pt, near_d, near_w = self._point(loc, node, ddt, look * (0.6 if off else 1.0))
        far_pt, far_d, _ = self._point(loc, node, ddt, look * p['far_look'])
        if p['apex'] > 0 and not off:
            # Línea de carrera: desplaza el punto de mira hacia el interior de la curva que viene.
            turn = float(np.arctan2(d[0] * far_d[1] - d[1] * far_d[0], np.dot(d, far_d)))   # < 0: gira a la derecha
            shift = -p['apex'] * float(np.clip(turn / p['turn_full'], -1.0, 1.0)) * max(near_w / 2 - p['edge_margin'], 0.0)
            near_pt = np.asarray(near_pt, np.float64) + shift * np.array([near_d[1], 0.0, -near_d[0]])
        near = self._angle_to(near_pt, loc, fwd, right)
        far = self._angle_to(far_pt, loc, fwd, right)
        angle = near if off else (1 - p['far_weight']) * near + p['far_weight'] * far
        powerup = k.get('powerup')
        has_item = (powerup['num'] if isinstance(powerup, dict) else k.get('powerup_num', 0)) > 0
        if items is not None and not off:
            aim_z = look * np.cos(near)
            angle += self._item_offset(items, look * np.sin(near), aim_z, lateral, has_item, float(k['energy']))
        if karts is not None and not off and p['pass_margin'] > 0:
            angle += self._pass_offset(karts, look * np.sin(near), look * np.cos(near), lateral, speed)
        act['steer'] = float(np.clip(angle / p['steer_full'], -1.0, 1.0))
        act['acceleration'] = 1.0
        curve = max(abs(near), abs(far))
        if abs(near) > p['brake_angle'] and speed > p['brake_speed']:
            act['acceleration'], act['brake'] = 0.0, True
        elif not off and speed > p['drift_speed']:
            skidding = float(k.get('skeed_factor', 1.0)) > 1.001
            act['drift'] = abs(angle) > (p['drift_off'] if skidding else p['drift_on'])
            held = self.skid_ticks / self.hz
            if skidding and held < p['skid_hold']:
                act['drift'] = True                     # no soltar antes de cobrar el premio
            if p['snake'] > 0:
                straight = curve < p['snake_angle'] and speed > p['snake_speed']
                if self.snake_on:
                    if skidding and held >= max(p['skid_hold'], 1.02):
                        self.snake_on = False           # premio cobrado: soltar
                        act['drift'] = False
                    elif not straight and not skidding and self.snake_kick == 0:
                        self.snake_on = False
                    else:
                        act['drift'] = True
                elif straight and not skidding and not act['drift'] and self.since_skid > p['snake_gap'] * self.hz:
                    self.snake_on, self.snake_kick = True, 4
                    self.snake_dir = -self.snake_dir
                    act['drift'] = True
                if self.snake_kick > 0:                 # el sentido del derrape lo fija el volante al empezar
                    act['steer'] = float(self.snake_dir * p['snake_steer'])
                    self.snake_kick -= 1
        else:
            self.snake_on, self.snake_kick = False, 0
        skidding_now = float(k.get('skeed_factor', 1.0)) > 1.001
        self.skid_ticks = self.skid_ticks + 1 if skidding_now else 0
        self.since_skid = 0 if skidding_now else self.since_skid + 1
        if (not off and float(k['energy']) > 0.5 and curve < p['nitro_angle'] and speed > p['nitro_speed']):
            act['nitro'] = True
        if has_item and not off and curve < p['fire_angle'] and speed > 10.0:
            act['fire'] = True              # se mantiene pulsado; quien conduce lo convierte en pulsaciones
        # atascado: lleva un rato acelerando sin moverse
        self.slow_ticks = self.slow_ticks + 1 if (speed < 1.5 and self.racing_ticks > 2 * self.hz) else 0
        if self.slow_ticks > p['rescue_after'] * self.hz:
            act['rescue'] = True
            self.slow_ticks = 0
        return act


def relabel(tel, geo, params=None, items=None, karts=None):
    """Vuelve a anotar una grabación con el instructor (p. ej. tras ajustar sus parámetros).
    Usa solo la telemetría guardada; devuelve la matriz de acciones (ticks, 8)."""
    from . import telemetry as T
    hz = tel['meta']['hz']
    driver = Expert(geo, params, bool(tel['meta'].get('reverse')), hz)
    col = {name: T.column(tel, name) for name in ('x', 'y', 'z', 'yaw', 'speed', 'distance_down_track', 'energy',
                                                  'on_road', 'jumping', 'skid_factor', 'node', 'powerup_num')}
    out = np.zeros((len(tel['data']), len(T.ACTION_COLS)), np.float32)
    for i in range(len(out)):
        yaw = float(col['yaw'][i])
        loc = (float(col['x'][i]), float(col['y'][i]), float(col['z'][i]))
        node = int(col['node'][i])
        k = {'location': loc, 'front': (loc[0] + np.sin(yaw), loc[1], loc[2] + np.cos(yaw)),
             'speed': float(col['speed'][i]), 'distance_down_track': float(col['distance_down_track'][i]),
             'energy': float(col['energy'][i]), 'is_on_road': col['on_road'][i] > 0.5,
             'jumping': col['jumping'][i] > 0.5, 'skeed_factor': float(col['skid_factor'][i]),
             'powerup_num': float(col['powerup_num'][i]),
             'node': node if node >= 0 else None}
        a = driver.act(k, tel['phase'][i] == 2, None if items is None else items[i],
                       None if karts is None else karts[i])
        out[i, :7] = [float(a[n]) for n in T.ACTION_COLS[:7]]
    return out
