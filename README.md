# Piloto autónomo para SuperTuxKart

## 📦 Entrega del grupo **Comando Especiales**

**Descargar el zip de entrega:**
**[comando_especiales.zip](https://github.com/juanpedrovv/stk-piloto-autonomo/releases/download/entrega-2026-11-30/comando_especiales.zip)** (20 MB)

| Qué | Dónde |
|---|---|
| Zip de entrega (`comando_especiales/` con `agent.json`, `agent.py`, `pilot_model.py`, `requirements.txt`, `weights/model.pt`) | [Descarga directa](https://github.com/juanpedrovv/stk-piloto-autonomo/releases/download/entrega-2026-11-30/comando_especiales.zip) |
| Los mismos archivos, sin comprimir | [`agents/piloto/`](agents/piloto/) |
| Pesos del modelo | [`agents/piloto/weights/model.pt`](agents/piloto/weights/model.pt) |
| Código de entrenamiento y evaluación | [`stk_lab/`](stk_lab/) |

Verificado con `verificacion.py`: entrega ejecutable, pico de 206 MiB de 5120 MiB de VRAM, 240 acciones válidas
(medido con el mismo código y los pesos del piloto con refuerzo; el zip final lleva los pesos de la ronda 4, misma red).

---

Proyecto del curso de Deep Learning: un agente que conduce un kart en SuperTuxKart **viendo solo la
imagen del juego** y compite contra los agentes de los otros grupos (lunes 30 de noviembre, 17:00).

> **¿Quieres probar o entrenar tu propia versión?** Lee [`docs/GUIA_ENTRENAR.md`](docs/GUIA_ENTRENAR.md).
> Los pilotos de etapas anteriores están en el release `modelos-2026-11-27`.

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
| **Entregado: DAgger ronda 4 (`agents/piloto/weights/model.pt`)** | **4,0** (4,62 en 120 carreras) | 38 % | 50 % | **100 %** |
| Ronda 4 + refuerzo PPO 5,5 h | 4,60 (empate con la ronda 4 en las mismas 120 carreras) | 25 % | 41 % | 99 % |
| Instructor (techo; usa el mapa interno) | ~3,1 | ~50 % | ~65 % | 95 % |

### Día de la competencia (30-nov)

- Formato: 6 rutas; Fácil (hacienda, scotland), Media (candela_city) y Alta (black_forest, stk_enterprise, final).
- En Fácil los pilotos ganan 90–95 % de las carreras. En Media rinden peor que en Alta (puesto 6,3 frente a 4,6):
  el kart propio tiene la velocidad limitada y el instructor consigue menos de la mitad de los impulsos.
- La herramienta oficial lee la imagen en todos los ticks y eso cambia un poco lo que ve el piloto (HUD, cámara):
  `--render-all` en `stk_lab.evaluate` y `stk_lab.record_drive` lo reproduce.
- Dos entrenamientos DAgger en Media y un afinado en el mapa revelado no superaron al piloto del día anterior.
- Se entrega la ronda 4: con los mapas conocidos fue la más regular en candela_city (Media) y en black_forest (Alta,
  le gana a 2+ bots en 5 de 6 carreras frente a 3 de 6 del piloto con refuerzo). En stk_enterprise ambos quedan últimos.
- Zip de entrega: `python -m stk_lab.make_entrega <nombre_grupo>`; pasa `verificacion.py` (206 MiB de 5120).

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
