"""Geometría de la pista: dónde está el centro del camino por delante del kart.

Con esto se calculan, para cada imagen grabada, "pistas" que el piloto no ve directamente pero que
le ayudan a aprender a leer la carretera: cuánto se ha desviado del centro, hacia dónde gira la
pista en los próximos metros, etc. Solo se usan durante el entrenamiento.
"""
from __future__ import annotations
import numpy as np

LOOKAHEADS = (8.0, 16.0, 30.0, 50.0)   # metros por delante del kart


class TrackGeo:
    def __init__(self, track):
        """track: dict de PySTKBackend.reset()['track'] (path_nodes, path_distance, path_width, length)."""
        nodes = np.asarray(track['path_nodes'], np.float64)          # (N, 2, 3): inicio y fin de cada tramo
        dist = np.asarray(track['path_distance'], np.float64)        # (N, 2): distancia de inicio y fin
        width = np.asarray(track['path_width'], np.float64).reshape(-1)
        order = np.argsort(dist[:, 0], kind='stable')
        self.nodes, self.dist, self.width = nodes[order], dist[order], width[order]
        self.length = float(np.asarray(track['length']).reshape(-1)[0])
        # Mapa de tramos en su orden original + a qué tramo se pasa después (para bifurcaciones y atajos).
        self.raw_nodes, self.raw_width = nodes, width
        self.seg_len = np.linalg.norm(nodes[:, 1] - nodes[:, 0], axis=1)
        if 'successors' in track:
            self.succ = [list(s) for s in track['successors']]
        elif 'successor_offsets' in track:
            off, val = np.asarray(track['successor_offsets']), np.asarray(track['successor_values'])
            self.succ = [list(val[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
        else:
            self.succ = None

    def walk(self, node, location, look):
        """Avanza `look` metros por la pista desde el tramo `node` donde está el kart, siguiendo siempre
        la ruta principal. Devuelve (punto, dirección unitaria XZ, ancho) o None si no hay mapa."""
        if self.succ is None or node is None or not 0 <= int(node) < len(self.raw_nodes):
            return None
        node = int(node)
        a, b = self.raw_nodes[node]
        seg = b - a
        t = float(np.clip(np.dot(np.asarray(location, np.float64) - a, seg) / max(np.dot(seg, seg), 1e-9), 0.0, 1.0))
        remaining = (1.0 - t) * self.seg_len[node]
        pos = t
        for _ in range(4 * len(self.raw_nodes)):
            if look <= remaining or not self.succ[node]:
                pos = min(pos + look / max(self.seg_len[node], 1e-6), 1.0) if look <= remaining else 1.0
                break
            look -= remaining
            node = int(self.succ[node][0])
            remaining, pos = self.seg_len[node], 0.0
        a, b = self.raw_nodes[node]
        d = np.array([b[0] - a[0], b[2] - a[2]])
        n = np.linalg.norm(d)
        return a + pos * (b - a), (d / n if n > 1e-6 else np.array([0.0, 1.0])), float(self.raw_width[node])

    def center(self, d):
        """Punto central y dirección (unitaria, plano XZ) de la pista a distancia d desde la salida."""
        d = float(d) % self.length
        j = int(np.searchsorted(self.dist[:, 0], d, side='right') - 1)
        j = max(0, min(j, len(self.dist) - 1))
        a, b = self.nodes[j]
        s0, s1 = self.dist[j]
        f = 0.0 if s1 <= s0 else min(max((d - s0) / (s1 - s0), 0.0), 1.0)
        direction = np.array([b[0] - a[0], b[2] - a[2]])
        norm = np.linalg.norm(direction)
        direction = direction / norm if norm > 1e-6 else np.array([0.0, 1.0])
        return a + f * (b - a), direction, float(self.width[j])

    def features(self, location, front, distance_down_track, reverse=False):
        """Devuelve [desvío lateral (-1..1 = bordes), error de rumbo (rad), 4 x (x derecha, z delante)]."""
        loc = np.asarray(location, np.float64)
        fwd = np.asarray(front, np.float64) - loc
        fwd = np.array([fwd[0], fwd[2]])
        n = np.linalg.norm(fwd)
        fwd = fwd / n if n > 1e-6 else np.array([0.0, 1.0])
        right = np.array([fwd[1], -fwd[0]])
        sign = -1.0 if reverse else 1.0
        c, direction, width = self.center(distance_down_track)
        direction = direction * sign
        track_right = np.array([direction[1], -direction[0]])
        delta = np.array([loc[0] - c[0], loc[2] - c[2]])
        lateral = float(np.dot(delta, track_right) / max(width / 2.0, 1e-3))
        heading = float(np.arctan2(fwd[0] * direction[1] - fwd[1] * direction[0], np.dot(fwd, direction)))
        out = [float(np.clip(lateral, -3.0, 3.0)), heading]
        for look in LOOKAHEADS:
            p, _, _ = self.center(distance_down_track + sign * look)
            v = np.array([p[0] - loc[0], p[2] - loc[2]])
            out += [float(np.dot(v, right)), float(np.dot(v, fwd))]
        return np.asarray(out, np.float32)


AUX_COLS = ('lateral', 'heading') + tuple(f'aim{int(l)}_{axis}' for l in LOOKAHEADS for axis in ('x', 'z'))
