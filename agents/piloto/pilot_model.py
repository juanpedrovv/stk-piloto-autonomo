"""La red del piloto. Este archivo es la ÚNICA definición del modelo: lo usan el entrenamiento
(stk_lab/train_bc.py) y el agente que compite (agent.py), para que nunca se desincronicen.

Entrada : las 3 últimas imágenes (la actual y las de 4 y 8 instantes atrás), reducidas a 320x180.
Salida  : volante (21 posiciones posibles), 6 botones y, solo para aprender mejor, unas "pistas"
          de la carretera (desvío del centro, hacia dónde gira la pista, velocidad...).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

FRAMES = 3                 # imágenes apiladas
FRAME_GAP_TICKS = 4        # separación entre ellas, en ticks de 60 Hz
STEER_BINS = 21
BUTTONS = ('acceleration', 'brake', 'nitro', 'drift', 'fire', 'rescue')
AUX_DIM = 12               # 10 de trackgeo.AUX_COLS + velocidad + en_pista
STYLES = 3                 # 0 = bot dificultad del curso, 1 = bot dificultad máxima, 2 = humano
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def steer_centers(device=None):
    return torch.linspace(-1.0, 1.0, STEER_BINS, device=device)


def downscale2(frame_u8):
    """(…, 3, 360, 640) uint8/float -> (…, 3, 180, 320) float 0..1; promedio de bloques 2x2."""
    x = frame_u8.float()
    lead = x.shape[:-3]
    x = F.avg_pool2d(x.reshape(-1, *x.shape[-3:]), 2)
    return (x / 255.0).reshape(*lead, *x.shape[-3:])


class PilotNet(nn.Module):
    def __init__(self, backbone='resnet18', pretrained=False):
        super().__init__()
        import torchvision
        net = getattr(torchvision.models, backbone)(weights='DEFAULT' if pretrained else None)
        old = net.conv1
        conv = nn.Conv2d(3 * FRAMES, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        with torch.no_grad():
            conv.weight.copy_(old.weight.repeat(1, FRAMES, 1, 1) / FRAMES)
        net.conv1 = conv
        features = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone_name = backbone
        self.backbone = net
        self.style = nn.Embedding(STYLES, 32)
        self.trunk = nn.Sequential(nn.Linear(features + 32, 512), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.steer = nn.Linear(512, STEER_BINS)
        self.buttons = nn.Linear(512, len(BUTTONS))
        self.aux = nn.Linear(512, AUX_DIM)
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN * FRAMES).view(1, -1, 1, 1))
        self.register_buffer('std', torch.tensor(IMAGENET_STD * FRAMES).view(1, -1, 1, 1))

    def forward(self, x, style):
        """x: (B, 9, 180, 320) float 0..1, la imagen más reciente primero. style: (B,) enteros."""
        h = self.backbone((x - self.mean) / self.std)
        h = self.trunk(torch.cat([h, self.style(style)], 1))
        return {'steer': self.steer(h), 'buttons': self.buttons(h), 'aux': self.aux(h)}

    @torch.no_grad()
    def act(self, x, style):
        out = self.forward(x, style)
        steer = (out['steer'].float().softmax(-1) * steer_centers(x.device)).sum(-1)
        return steer, out['buttons'].float().sigmoid(), out['aux'].float()
