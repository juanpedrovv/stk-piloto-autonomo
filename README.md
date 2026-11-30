# Piloto autónomo para SuperTuxKart

Proyecto del curso de Deep Learning: un agente que conduce un kart en SuperTuxKart **viendo solo la
imagen del juego** y compite contra los agentes de los otros grupos (lunes 30 de noviembre, 17:00).

> **¿Quieres probar o entrenar tu propia versión?** Lee [`docs/GUIA_ENTRENAR.md`](docs/GUIA_ENTRENAR.md).
> Los pilotos entrenados están en el release `modelos-2026-11-27`.

## El reto

- Entrada: imagen RGB 640×360 con el HUD, 30 veces por segundo. Salida: volante, acelerar, frenar,
  nitro, derrapar, disparar y rescate.
- Límite de 5 GB de VRAM. Pistas de la competencia no anunciadas (el motor solo trae 21; `mines`
  hace caer el motor, así que en la práctica son 20).
- Sin GPU local: todo el entrenamiento corre en Kaggle (2×T4), en dos cuentas.
- El kit del curso (`MarioKar/`, paquete `stk_agent`) da el simulador, un grabador de partidas y
  acceso a datos internos del juego (posición, velocidad, mapa de la pista) **solo para entrenar**.

## Cómo llegamos al piloto actual

1. **Primero un medidor** (`stk_lab/evaluate.py`): corre carreras contra la IA del juego y mide
   puesto, si termina, velocidad, tiempo fuera de pista, choques, rescates, derrapes, nitro y objetos.
   Todas las decisiones se tomaron con sus números.
2. **Copiar a los bots del juego (behavior cloning): falló.** ResNet-18 con 340 mil imágenes:
   terminaba el 33 % de las carreras, siempre último. Los bots dan volantazos contradictorios en la
   misma curva y nunca se atascan, así que la red no aprende a recuperarse.
3. **Instructor privilegiado + DAgger: funcionó.** `stk_lab/expert.py` es un conductor programado que
   usa el mapa interno de la pista (punto de mira sobre el grafo de tramos, derrape con histéresis,
   nitro en rectas, esquiva plátanos, recoge cajas, usa objetos; parámetros ajustados con búsqueda
   evolutiva). Conduce la red y el instructor anota en cada instante qué debió hacer; si la red se
   pierde más de 2 s, el instructor toma el volante (`stk_lab/record_drive.py`). Se reentrena con
   todo lo acumulado y se repite.
4. **Rescate automático** en el agente: si lleva 4 s sin avanzar, pide rescate.
5. **Lo que se probó y se descartó** (cada idea medida, no supuesta):
   - Enseñar al instructor a esquivar karts: al instructor le ayuda, pero al piloto lo empeora
     (puesto 7,5 frente a 4,1 en una prueba controlada). Se usa `stk_lab/expert_params_nopass.json`.
   - Cortar curvas, mantener derrapes ≥ 1 s y zigzag en rectas: más impulso pero menos velocidad media.
   - Entrenar a la vez con pistas invertidas y carreras de 3 vueltas: empeoró (se cambiaron varias
     cosas a la vez; la prueba controlada aisló la causa principal).

## Resultados (contra los 7 bots del juego, 20 pistas, 3 vueltas)

| Piloto | Puesto medio (de 8) | Gana | Podio | Termina |
|---|---|---|---|---|
| Copiando a los bots | 8 | 0 % | 0 % | 33 % |
| Instructor + DAgger (noche del 25) | 4,9 | 30 % | 45 % | 95 % |
| Afinado sin esquivar karts | 4,1 | 25 % | 40 % | 100 % |
| DAgger ronda 4 | 4,0 | 38 % | 50 % | 100 % |
| **Actual: ronda 4 + refuerzo PPO 5,5 h (`agents/piloto/weights/model.pt`)** | **4,35 vs 4,92 de la ronda 4 en las mismas 40 carreras** | 22 % | 40 % | **100 %** |
| Instructor (techo; usa el mapa interno) | ~3,1 | ~50 % | ~65 % | 95 % |

## El modelo (`agents/piloto/pilot_model.py`)

- ResNet-18 preentrenada en ImageNet, 11,5 M de parámetros, menos de 1 GB de VRAM.
- Entrada: 3 imágenes seguidas (ahora, −67 ms, −133 ms) reducidas a 320×180, apiladas en 9 canales.
- Salidas: volante como clasificación en 21 posiciones (etiqueta suavizada), 6 botones como
  clasificación binaria y cabezas auxiliares que predicen la geometría de la pista (desvío del centro,
  curva que viene, velocidad), usadas solo como pérdida extra.
- Aumentación: espejo horizontal (invirtiendo el volante), color y desplazamientos.

## Estructura

```
agents/piloto/        el agente que se entrega (agent.py + agent.json + pesos)
agents/acelera/       piloto de control que solo acelera (para validar el medidor)
stk_lab/              todo lo nuestro: medidor, instructor, grabadores, entrenamiento, lanzadores de Kaggle
refs/                 tiempos de referencia por tramo y geometría de las pistas
```

Archivos principales de `stk_lab/`: `evaluate.py` (medidor), `events.py` (fallos y aciertos),
`expert.py` (instructor), `record_drive.py` (grabación con instructor / DAgger), `train_bc.py`
(entrenamiento), `kaggle.py` (lanzar trabajos), `launch_v3.py` (receta vigente).

## Cómo ejecutarlo

Requiere el kit del curso descomprimido en `MarioKar/` (no está en el repositorio) y Python 3.11.

```powershell
uv venv --seed --python 3.11 .venv
cd MarioKar; ..\.venv\Scripts\python.exe install.py; cd ..
.venv\Scripts\python.exe -m pip install torch torchvision pillow
```

Probar el piloto en 3 pistas con el medidor (en CPU va lento, pero funciona):

```powershell
.venv\Scripts\python.exe -m stk_lab.evaluate --agent agents/piloto/agent.json --tracks lighthouse zengarden hacienda --seeds 1 --laps 3 --out runs/eval/prueba
```

Correr una carrera oficial con la herramienta del curso:

```powershell
.venv\Scripts\python.exe -m stk_agent play agents/piloto/agent.json --config MarioKar/configs/evaluation.json --out runs/play1
```

Entrenar en Kaggle: `python -m stk_lab.launch_v3 <cuenta> <nombre> ...` (ver la cabecera del archivo).
Las credenciales `kaggle.json` / `kaggle2.json` van en la raíz y **no** se suben.
