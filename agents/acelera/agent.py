"""Piloto mínimo de control: acelera en línea recta y nunca gira.

No es un candidato; sirve para comprobar que el medidor detecta fallos (se sale y choca)
y como suelo de comparación: cualquier piloto entrenado debe superarlo con claridad.
"""
from stk_agent import Action


class Agent:
    def __init__(self, config: dict):
        self.config = config

    def reset(self):
        pass

    def act(self, rgb) -> Action:
        return Action(acceleration=1.0)

    def close(self):
        pass
