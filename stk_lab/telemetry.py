"""Telemetría compacta por tick de UN kart, tomada del estado privilegiado del simulador.

Sirve igual para un piloto nuestro, para un bot del juego o para una partida humana.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

RACING_PHASES = ('GO_PHASE', 'MUSIC_PHASE', 'RACE_PHASE')
COUNTDOWN_PHASES = ('READY_PHASE', 'SET_PHASE')
ACTION_COLS = ('steer', 'acceleration', 'brake', 'nitro', 'drift', 'fire', 'rescue', 'look_back')
COLS = ('overall_distance', 'distance_down_track', 'speed', 'on_road', 'jumping', 'position', 'energy',
        'powerup_type', 'powerup_num', 'attachment_type', 'shield_time', 'skid_factor', 'finished_laps',
        'finished', 'x', 'y', 'z', 'vx', 'vy', 'vz', 'yaw', 'node')


def enum_names():
    """Nombres de objetos y estados del juego (los enteros del estado no son autoexplicativos)."""
    try:
        import pystk2
    except ImportError:
        from stk_agent.runtime import register_dll_directory
        register_dll_directory()
        import pystk2

    def table(enum):
        return {int(v.value): name for name, v in enum.__members__.items()}
    return {'attachment': table(pystk2.Attachment.Type), 'powerup': table(pystk2.Powerup.Type)}


def kart_row(state, slot):
    for row in state['karts']:
        if row['id'] == slot:
            return row
    raise KeyError(slot)


def action_array(action):
    if action is None:
        return np.full(len(ACTION_COLS), np.nan, np.float32)
    get = action.get if isinstance(action, dict) else lambda k, d=0: getattr(action, k, d)
    return np.asarray([float(get(k, 0) or 0) for k in ACTION_COLS], np.float32)


class Recorder:
    def __init__(self, slot, tick_hz):
        self.slot, self.hz = slot, tick_hz
        self.rows, self.actions, self.phase = [], [], []

    def add(self, state, action=None):
        """state: dict de stk_agent.backend.extract_world; action: la aplicada en ESTE tick (o None)."""
        k = kart_row(state, self.slot)
        loc, vel = np.asarray(k['location'], float), np.asarray(k['velocity'], float)
        fwd = np.asarray(k['front'], float) - loc
        yaw = float(np.arctan2(fwd[0], fwd[2]))     # rumbo del kart en el plano del suelo
        self.rows.append((
            k['overall_distance'], k['distance_down_track'], k['speed'], bool(k['is_on_road']),
            bool(k['jumping']), k['position'], k['energy'], k['powerup']['type'], k['powerup']['num'],
            k['attachment']['type'], k['shield_time'], k['skeed_factor'], k['finished_laps'],
            bool(k['has_finished_race']), *loc, *vel, yaw, -1 if k.get('node') is None else k['node']))
        phase = state.get('phase', '')
        self.phase.append(2 if phase in RACING_PHASES else 1 if phase in COUNTDOWN_PHASES else 0)
        self.actions.append(action_array(action))

    def result(self, **meta):
        return {'data': np.asarray(self.rows, np.float32).reshape(-1, len(COLS)),
                'phase': np.asarray(self.phase, np.int8),
                'actions': np.asarray(self.actions, np.float32).reshape(-1, len(ACTION_COLS)),
                'meta': {'hz': self.hz, 'slot': self.slot, **meta}}


def save(path, tel):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, data=tel['data'], phase=tel['phase'], actions=tel['actions'],
                        meta=np.asarray(json.dumps(tel['meta'])))


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {'data': f['data'], 'phase': f['phase'], 'actions': f['actions'],
                'meta': json.loads(str(f['meta']))}


def column(tel, name):
    i = COLS.index(name)
    if i >= tel['data'].shape[1]:
        if name == 'yaw':   # grabaciones antiguas sin rumbo: se aproxima con la dirección del movimiento
            return np.arctan2(tel['data'][:, COLS.index('vx')], tel['data'][:, COLS.index('vz')])
        raise KeyError(name)
    return tel['data'][:, i]


def action(tel, name):
    return tel['actions'][:, ACTION_COLS.index(name)]
