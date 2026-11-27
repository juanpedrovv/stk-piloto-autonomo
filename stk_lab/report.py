"""Resumen de varias carreras: medias con intervalo de confianza y desglose por pista."""
from __future__ import annotations
import numpy as np

# (clave, etiqueta, formato, "más alto es mejor")
MAIN = [
    ('posicion_final', 'Puesto final', '{:.2f}', False),
    ('termino', 'Terminó la carrera', '{:.0%}', True),
    ('velocidad_media', 'Velocidad media (m/s)', '{:.2f}', True),
    ('tiempo_perdido_vs_ref_s', 'Tiempo perdido vs referencia (s)', '{:.1f}', False),
    ('fuera_pista_s', 'Fuera de pista (s)', '{:.1f}', False),
    ('atascado_s', 'Atascado (s)', '{:.1f}', False),
    ('rescates', 'Rescates', '{:.2f}', False),
    ('choques', 'Choques', '{:.2f}', False),
    ('sentido_contrario_s', 'Sentido contrario (s)', '{:.1f}', False),
    ('golpes_objeto', 'Golpes de objetos', '{:.2f}', False),
    ('con_impulso_frac', 'Tiempo con impulso', '{:.0%}', True),
    ('derrapes_nivel1', 'Derrapes con premio nivel 1', '{:.2f}', True),
    ('derrapes_nivel2', 'Derrapes con premio nivel 2', '{:.2f}', True),
    ('derrapes_sin_premio', 'Derrapes sin premio', '{:.2f}', False),
    ('nitro_recogido', 'Nitro recogido', '{:.1f}', True),
    ('nitro_usado', 'Nitro usado', '{:.1f}', True),
    ('nitro_desperdiciado_s', 'Nitro desperdiciado (s)', '{:.1f}', False),
    ('objetos_recogidos', 'Objetos recogidos', '{:.2f}', True),
    ('objetos_usados', 'Objetos usados', '{:.2f}', True),
    ('adelantamientos', 'Adelantamientos', '{:.2f}', True),
    ('salida_reaccion_s', 'Reacción en la salida (s)', '{:.2f}', False),
    ('salida_en_falso', 'Salida en falso (penaliza 1 s)', '{:.0%}', False),
    ('salida_turbo', 'Turbo de salida (0-2)', '{:.2f}', True),
    ('pista_recorrida_frac', 'Pista recorrida', '{:.0%}', True),
]


def bootstrap(values, n=2000, seed=0, level=0.9):
    v = np.asarray([float(x) for x in values if x is not None], float)
    if len(v) == 0:
        return None
    if len(v) == 1:
        return {'media': float(v[0]), 'lo': float(v[0]), 'hi': float(v[0]), 'n': 1}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {'media': float(v.mean()), 'lo': float(lo), 'hi': float(hi), 'n': int(len(v))}


def summarize(rows):
    """rows: lista de dicts con 'track' y 'metrics'."""
    ok = [r for r in rows if r['metrics'].get('valid')]
    total = {key: bootstrap([r['metrics'].get(key) for r in ok]) for key, *_ in MAIN}
    tracks = {}
    for r in ok:
        tracks.setdefault(r['track'], []).append(r['metrics'])
    by_track = {
        name: {key: (float(np.mean([m[key] for m in ms if m.get(key) is not None]))
                     if any(m.get(key) is not None for m in ms) else None)
               for key in ('posicion_final', 'termino', 'velocidad_media', 'tiempo_perdido_vs_ref_s',
                           'fuera_pista_s', 'rescates', 'choques', 'con_impulso_frac')}
        for name, ms in sorted(tracks.items())}
    return {'carreras': len(rows), 'validas': len(ok), 'total': total, 'por_pista': by_track}


def to_text(summary, title=''):
    lines = [f'== {title} ==' if title else '== Resumen ==',
             f"Carreras: {summary['validas']} válidas de {summary['carreras']}  (intervalo al 90 %)"]
    for key, label, fmt, _ in MAIN:
        s = summary['total'].get(key)
        if s is None:
            continue
        lines.append(f"  {label:<34} {fmt.format(s['media']):>8}   [{fmt.format(s['lo'])} – {fmt.format(s['hi'])}]")
    lines.append('Por pista:')
    for name, m in summary['por_pista'].items():
        loss = m['tiempo_perdido_vs_ref_s']
        lines.append(
            f"  {name:<22} puesto {m['posicion_final']:.1f} | terminó {m['termino']:.0%} | "
            f"{m['velocidad_media']:.1f} m/s | fuera {m['fuera_pista_s']:.1f} s | rescates {m['rescates']:.1f} | "
            f"choques {m['choques']:.1f}" + (f" | pierde {loss:.1f} s" if loss is not None else ''))
    return '\n'.join(lines)
