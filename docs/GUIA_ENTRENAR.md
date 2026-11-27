# Guía: usar y entrenar tu propia versión del piloto

Esta guía es para quien llega al repositorio y quiere (1) probar el piloto actual y (2) entrenar una
versión propia partiendo de él. Para la historia del proyecto y los resultados, ver el `README.md`.

## 1. Qué hay en el repositorio y qué no

| Está | No está (y por qué) |
|---|---|
| `agents/piloto/`: el agente que se entrega, con el piloto actual en `weights/model.pt` | El kit del curso `MarioKar/` (es del curso; cópialo de tu entrega) |
| `stk_lab/`: medidor, instructor, grabación, entrenamiento, refuerzo, lanzadores de Kaggle | Credenciales `kaggle*.json` (cada uno usa las suyas) |
| `refs/`: tiempos de referencia y geometría de las 21 pistas | Datos grabados (pesan GB; se regeneran en Kaggle) |
| Release `modelos-2026-11-27`: los 4 pilotos entrenados | Los libros (derechos de autor) |

## 2. Preparar el entorno (una vez)

El motor exige **Python 3.11 de 64 bits**. Desde la raíz del repositorio, con el kit del curso
descomprimido en `MarioKar/`:

```powershell
uv venv --seed --python 3.11 .venv
cd MarioKar; ..\.venv\Scripts\python.exe install.py; cd ..
.venv\Scripts\python.exe -m pip install torch torchvision pillow
.venv\Scripts\python.exe -m stk_agent doctor --engine --look-back --config MarioKar/configs/test_collect.json
```

(En Linux, cambia `.venv\Scripts\python.exe` por `.venv/bin/python`.)

## 3. Los modelos

- `agents/piloto/weights/model.pt` = **piloto de entrega** (viene con el repositorio).
- Los 4 pilotos entrenados están en el release (archivos en fp16, se cargan igual):

```powershell
gh release download modelos-2026-11-27 --repo juanpedrovv/stk-piloto-autonomo --dir modelos
```

| Archivo | Qué es | Puesto medio* |
|---|---|---|
| `piloto_r4_entrega.pt` | Piloto de entrega: DAgger continuado, ronda 4 | 4,0 |
| `piloto_abl_nopass.pt` | Afinado del de la noche del 25, instructor sin esquivar karts | 4,1 |
| `piloto_desde_cero_r3.pt` | Reconstruido desde cero en las 20 pistas | 4,6 |
| `piloto_noche25_c_r3.pt` | Primer piloto bueno (noche del 25) | 4,9 |

\* Contra los 7 bots del juego (dificultad 2), 20 pistas, 3 vueltas. Menor es mejor.

**El modelo:** ResNet-18 (ImageNet) con 3 imágenes apiladas (9 canales, 320×180), volante como
clasificación en 21 posiciones, 6 botones binarios y cabezas auxiliares de geometría de pista
(solo como pérdida extra). Definición única en `agents/piloto/pilot_model.py`.

## 4. Probar un piloto

Con el medidor del proyecto (guarda puesto, salidas de pista, choques, rescates, derrapes, objetos…):

```powershell
.venv\Scripts\python.exe -m stk_lab.evaluate --agent agents/piloto/agent.json --checkpoint modelos/piloto_r4_entrega.pt --tracks lighthouse hacienda --seeds 1 --laps 3 --out runs/eval/prueba
```

Para que el proceso del piloto use otro Python (por ejemplo uno con torch y GPU) añade
`--agent-python <ruta>`; para combinar varios pilotos: `--set "checkpoints=[\"a.pt\",\"b.pt\"]"`.

Con la herramienta oficial del curso (formato de la competencia):

```powershell
.venv\Scripts\python.exe -m stk_agent play agents/piloto/agent.json --config MarioKar/configs/evaluation.json --out runs/play1
```

En CPU el piloto tarda ~50 ms por decisión; en GPU, ~3 ms.

## 5. Cómo se entrena (la idea)

1. **Instructor** (`stk_lab/expert.py`): conductor programado que usa el mapa interno de la pista. Solo
   existe al entrenar. Sus parámetros: `stk_lab/expert_params_nopass.json` (**usa este**).
2. **DAgger** (`stk_lab/record_drive.py`): conduce tu piloto y el instructor anota en cada instante qué
   debió hacer; si el piloto se pierde más de 2 s, el instructor toma el volante. Graba imagen + etiqueta.
3. **Entrenar** (`stk_lab/train_bc.py`): clasificación del volante + botones con lo acumulado.
4. Repetir 2–3 varias rondas y **medir cada ronda** con el medidor (sección 7).
5. **Refuerzo opcional** (`stk_lab/rl_ppo.py`): PPO sobre el piloto, visión congelada, crítico con datos
   internos y penalización KL hacia el piloto de partida.

La receta completa está en `stk_lab/launch_v3.py` (lanzador de Kaggle).

## 6. Entrenar en tu propia cuenta de Kaggle

**a) Credenciales.** Descarga tu `kaggle.json` (Kaggle → Settings → API) a la raíz del repositorio y
crea `kaggle_accounts.json` (no se sube a git) con tu usuario:

```json
{"1": {"file": "kaggle.json", "wheel_dataset": "TU_USUARIO/stk-sim-wheel"}}
```

**b) Sube el simulador como dataset privado** (una vez). Crea una carpeta con el wheel de Linux
(`MarioKar/native/wheels/*manylinux*.whl`) y un `dataset-metadata.json`:

```json
{"title": "stk-sim-wheel", "id": "TU_USUARIO/stk-sim-wheel", "licenses": [{"name": "other"}]}
```

```powershell
kaggle datasets create -p carpeta_del_wheel
```

**c) Sube el piloto de partida como dataset privado** (por ejemplo `piloto_r4_entrega.pt` con
`"id": "TU_USUARIO/stk-pilot-init"`), igual que en el paso anterior.

**d) Lanza la receta** desde la raíz del repositorio (con el Python que tenga el CLI `kaggle`):

```powershell
python -m stk_lab.launch_v3 1 mi-entreno continue TU_USUARIO/stk-pilot-init "*piloto_r4_entrega.pt" 900 4
python -m stk_lab.kaggle status --account 1 --name mi-entreno
python -m stk_lab.kaggle output --account 1 --name mi-entreno --dest runs/kaggle/mi-entreno --pattern "evals.tar|ckpt/"
```

Argumentos de `launch_v3`: cuenta, nombre del notebook, `continue`, dataset con el piloto, patrón del
archivo, semilla base (cámbiala para no repetir carreras) y número de rondas (cada ronda ≈ 2,2 h).
Resultado: `ckpt/r1.pt … rN.pt` y `evals.tar` con las mediciones de cada ronda.

Para el refuerzo, con el mismo dataset (en PowerShell, comillas simples para que no se ejecute `$(...)` en tu PC):

```powershell
python -m stk_lab.kaggle push --account 1 --name mi-rl --torch --dataset-source TU_USUARIO/stk-pilot-init --cmd 'F=$(find /kaggle/input -name piloto_r4_entrega.pt | head -1); cp $F /tmp/init.pt' --cmd '{PY} -m stk_lab.rl_ppo --init /tmp/init.pt --out /kaggle/working/rl --minutes 300'
```

**Trampas de Kaggle que ya nos costaron horas:**
- Si un notebook queda en `QUEUED` más de ~3 min, no sale: bórralo (`python -m stk_lab.kaggle delete …`) y
  relánzalo con **otro nombre**.
- Una cuenta solo corre **un** trabajo con GPU a la vez; 30 h de GPU por semana (se renueva viernes 19:00
  hora de Perú). El contador de horas de la API no es fiable: mira la web.
- La salida de un notebook que terminó en `ERROR` **no** se puede usar como entrada de otro: sube los
  pesos como dataset.
- `/kaggle/working` tiene 20 GB: los datos grabados van a `/tmp` (los lanzadores ya lo hacen).
- No uses `DataParallel` con 2 GPU: falla con "CUDA misaligned address".
- La pista `mines` hace caer el motor: los lanzadores la excluyen (`all20`).

## 7. Comparar versiones de forma justa

- Siempre **20 pistas, 3 vueltas** (formato del curso) y **las mismas semillas** para todos los
  candidatos; semillas que nunca se usaron para entrenar (usamos 101–106).
- Mínimo **40 carreras** por candidato: con 20 la diferencia entre dos pilotos suele ser ruido.
- Mira puesto medio, % de victorias, % de podio y % de carreras terminadas; el medidor también guarda
  telemetría por carrera para ver *dónde* falla.
- Cambia **una sola cosa por experimento**. El 26 cambiamos tres a la vez y perdimos un día averiguando
  cuál de ellas empeoró al piloto.

## 8. Lo que ya se probó y NO funcionó

| Idea | Resultado |
|---|---|
| Copiar a los bots del juego | Terminaba 33 % de las carreras: etiquetas contradictorias |
| Instructor que esquiva karts | Al instructor le ayuda; al piloto lo empeora (puesto 7,5 frente a 4,1) |
| Pistas invertidas + carreras de 3 vueltas + instructor nuevo a la vez | Empeoró (causa principal: esquivar karts) |
| Cortar curvas, mantener derrapes ≥ 1 s, zigzag en rectas | Más impulso pero menor velocidad media |
| Reconstruir desde cero en vez de continuar | Puesto 4,6 frente a 4,0 |

## 9. Ideas abiertas

- Estrategia de objetos (guardar el chicle como escudo, disparar solo con un rival delante), probada
  con su propia comparación controlada.
- Ajustar la recompensa del refuerzo (más peso a no salirse de pista).
- Combinar varios pilotos (ensemble) si la máquina de la competencia tiene GPU.
