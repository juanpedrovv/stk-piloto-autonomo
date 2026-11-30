"""El piloto que compite: mira la imagen del juego y decide los controles con la red entrenada.

Es autónomo: solo usa las imágenes que recibe. Recuerda las últimas para percibir el movimiento.
"""
from __future__ import annotations
from collections import deque
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_model as PM  # noqa: E402
try:
    from stk_agent import Action  # noqa: E402
except Exception:      # fuera del kit del curso (p. ej. un verificador): se devuelve un diccionario
    Action = None

POLICY_TICKS = 2     # el juego pide una acción cada 2 ticks (30 veces por segundo)


class Agent:
    def __init__(self, config: dict):
        self.config = config
        want = config.get('device', 'auto')
        self.device = torch.device('cuda' if want in ('auto', 'cuda') and torch.cuda.is_available() else 'cpu')
        # Uno o varios pilotos: con "checkpoints" (lista) se promedian sus decisiones (conjunto / ensemble).
        here = Path(__file__).resolve().parent
        paths = config.get('checkpoints') or [config['checkpoint']]
        self.models = []
        for path in paths:
            path = Path(path) if Path(path).is_absolute() else here / path
            state = torch.load(path, map_location='cpu', weights_only=False)
            model = PM.PilotNet(state['config']['backbone'], pretrained=False)
            model.load_state_dict(state['model'])
            model.to(self.device).eval()
            if self.device.type == 'cuda':
                model.half()
            self.models.append(model)
        self.style = torch.tensor([int(config.get('style', 1))], device=self.device)
        self.threshold = {name: float(config.get('threshold_' + name, 0.5)) for name in PM.BUTTONS}
        self.gap = PM.FRAME_GAP_TICKS // POLICY_TICKS          # cada cuántas llamadas hay una imagen "antigua"
        self.history = deque(maxlen=self.gap * (PM.FRAMES - 1) + 1)
        torch.set_grad_enabled(False)
        # Red de seguridad: los bots de los que aprendió nunca pulsan "rescate" (el juego los rescata solo),
        # así que el piloto no lo aprende. Si lleva un rato acelerando sin moverse, pide el rescate.
        self.auto_rescue = bool(config.get('auto_rescue', True))
        self.rescue_speed = float(config.get('rescue_speed', 6.0))      # m/s que la red estima llevar
        self.rescue_motion = float(config.get('rescue_motion', 0.012))  # cambio medio entre imágenes seguidas
        self.rescue_window = int(config.get('rescue_window_calls', 120))  # 4 s a 30 llamadas/s
        self.rescue_fraction = float(config.get('rescue_fraction', 0.75))  # parte de la ventana "sin avanzar"
        self.slow = deque(maxlen=self.rescue_window)
        self.trace_path = config.get('trace')
        self.trace = []
        self.reset()

    def reset(self):
        self.history.clear()
        self.accel_calls = 0
        self.calls = 0
        self.cooldown = 0
        self.slow.clear()

    def act(self, rgb):
        frame = torch.from_numpy(np.ascontiguousarray(rgb)).to(self.device).permute(2, 0, 1)
        frame = PM.downscale2(frame)                                         # (3, 180, 320) en 0..1
        self.history.append(frame)
        h = list(self.history)
        picks = [h[max(len(h) - 1 - k * self.gap, 0)] for k in range(PM.FRAMES)]   # la más reciente primero
        x = torch.cat(picks, 0).unsqueeze(0)
        if self.device.type == 'cuda':
            x = x.half()
        if len(self.models) == 1:
            steer, buttons, aux = self.models[0].act(x, self.style)
        else:
            # promedio de las distribuciones del volante (no de los valores) y de las probabilidades de botón
            outs = [m(x, self.style) for m in self.models]
            probs = torch.stack([o['steer'].float().softmax(-1) for o in outs]).mean(0)
            steer = (probs * PM.steer_centers(x.device)).sum(-1)
            buttons = torch.stack([o['buttons'].float().sigmoid() for o in outs]).mean(0)
            aux = torch.stack([o['aux'].float() for o in outs]).mean(0)
        p = dict(zip(PM.BUTTONS, buttons[0].tolist()))
        on = {name: p[name] > self.threshold[name] for name in PM.BUTTONS}
        speed = float(aux[0, 10]) * 25.0                                # velocidad que la red cree llevar
        motion = float((picks[0][:, 30:150, 50:270] - h[-2][:, 30:150, 50:270]).abs().mean()) if len(h) > 1 else 1.0
        if self.trace_path is not None:
            self.trace.append((speed, motion, float(aux[0, 11]), p['acceleration']))
        self.accel_calls += on['acceleration']
        self.cooldown = max(self.cooldown - 1, 0)
        # "Sin avanzar": acelera pero la imagen casi no cambia, o la red estima que va muy lento.
        self.slow.append(bool(on['acceleration']) and (speed < self.rescue_speed or motion < self.rescue_motion))
        stuck = len(self.slow) == self.slow.maxlen and sum(self.slow) >= self.rescue_fraction * len(self.slow)
        if self.auto_rescue and stuck and self.accel_calls > 90 and self.cooldown == 0:
            on['rescue'] = True
            self.slow.clear()
            self.cooldown = 90
        self.calls += 1
        on['fire'] = on['fire'] and (self.calls // 2) % 2 == 0      # el juego dispara al pulsar, no al mantener
        action = dict(steer=float(np.clip(steer.item(), -1.0, 1.0)),
                      acceleration=1.0 if on['acceleration'] else 0.0,
                      brake=bool(on['brake']), nitro=bool(on['nitro']), drift=bool(on['drift']),
                      fire=bool(on['fire']), rescue=bool(on['rescue']))
        return Action(**action) if Action is not None else action

    def close(self):
        if self.trace_path and self.trace:
            np.save(self.trace_path, np.asarray(self.trace, np.float32))
