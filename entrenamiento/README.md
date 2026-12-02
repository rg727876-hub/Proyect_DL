# Kit de entrenamiento: informes explicativos de deepfakes (Grupo 7)

Con este kit se entrena, desde cero, una red que recibe un segmento de 2 s de video, una foto y
3 s de voz auténticos de la persona, y redacta en español un informe de autenticidad. El informe
dice si el rostro fue manipulado, si la voz fue cambiada, si los labios coinciden con el audio,
y termina con una conclusión.

**Todo el modelo y todos los falsos son propios del grupo.** No se usa ningún modelo
preentrenado de terceros dentro de la red, ni herramientas de terceros para fabricar falsos.
YuNet (OpenCV) solo se usa para ubicar y recortar el rostro, igual que en la limpieza de datos.

```
datos (Drive)            01 falsos propios ─► 02 informes ─► 03 entradas ─► 03b preentreno propio
dataset_v3 (3093 clips)                                                        │
                                       06 comparar ◄─ 05 evaluar ◄─ 04 entrenar (6 estrategias)
```

## 1. Preparar el entorno (una sola vez)

Recomendado: Python 3.11, una GPU NVIDIA de 8 GB o más y CUDA 12.x.

```bash
python3.11 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_gpu.txt
```

## 2. Descargar el dataset

1. Descarga `dataset_v3.zip` desde Google Drive: **[ENLACE PENDIENTE]**.
2. Descomprímelo en `entrenamiento/datos/`, de modo que quede `entrenamiento/datos/dataset_v3/manifest.csv`.
3. Importa el dataset y verifica que no haya fugas:

```bash
python 00_importar_dataset_v3.py --dataset datos/dataset_v3
python verificar_fugas.py
```

Los modelos de OpenCV para detectar rostros (YuNet y SFace, `.onnx`) se descargan solos la
primera vez en `datos/modelos/`. Si la máquina no tiene internet, cópialos desde el zip.

## 3. Correr el pipeline

```bash
python 01_generar_falsos.py --limite 10     # prueba con 10 clips; revisar datos/falsos/ a mano
python 01_generar_falsos.py                 # todo (se puede cortar y reanudar)
python verificar_fugas.py --hash            # vuelve a comprobar fugas, ahora con los falsos
python 02_construir_informes.py
python 03_preparar_entradas.py --aumentos 2 # recortes y audio; 2 versiones aumentadas por clip de train
python 03b_preentrenar.py                   # preentrenamiento propio de las CNN (tareas auxiliares)

# Comparación de estrategias (una corrida por estrategia)
python 04_entrenar.py --estrategia desde_cero
python 04_entrenar.py --estrategia congelado
python 04_entrenar.py --estrategia ajuste_fino
python 04_entrenar.py --estrategia sin_referencias
python 04_entrenar.py --estrategia sin_aumentacion
python 04_entrenar.py --estrategia solo_clasificador

python 05_evaluar.py --modelo salidas/<carpeta> --split val    # una vez por corrida
python 06_comparar.py --split val                              # tabla y gráfico comparativos
python 05_evaluar.py --modelo salidas/<mejor> --split test     # UNA sola vez, al final
python 06_comparar.py --split test
```

Todos los scripts se pueden interrumpir y volver a correr: saltan lo que ya está hecho.
El modelo final se elige **solo con val**; test se usa una sola vez, para el informe.

### Prueba rápida sin datos reales

```bash
python 01_generar_falsos.py --simular --limite 5   # copia clips; solo etiquetas
python 02_construir_informes.py
python 03_preparar_entradas.py --aumentos 1
python 03b_preentrenar.py --epocas 1
python 04_entrenar.py --estrategia desde_cero --epocas 1 --limite 20
```

Los datos de `--simular` **no sirven para entrenar**. Antes de la corrida real, borra
`datos/falsos`, `datos/reales_norm`, `datos/manifiesto_falsos.csv`, `datos/caracteristicas` y `datos/preentreno`.

## Estrategias que se comparan

| Estrategia | CNN de rostro, boca y audio | Resto de la red | Qué mide |
|---|---|---|---|
| `desde_cero` | Pesos aleatorios, se entrenan | Se entrena | Línea base sin preentrenamiento |
| `congelado` | Preentrenadas por nosotros (03b) y **congeladas** | Se entrena | Extracción de características |
| `ajuste_fino` | Preentrenadas por nosotros, se siguen entrenando con lr × 0,1 | Se entrena | Fine-tuning |
| `sin_referencias` | Como `ajuste_fino` | Sin foto ni voz de referencia | Aporte de la identidad |
| `sin_aumentacion` | Como `ajuste_fino` | Sin versiones aumentadas | Aporte de la aumentación |
| `solo_clasificador` | Como `ajuste_fino` | Solo la cabeza de 4 clases; el informe sale de plantillas | Aporte de generar texto |

## Qué hace cada paso

| Paso | Entrada | Salida | Notas |
|---|---|---|---|
| 00 | `dataset_v3` | manifiesto + referencias | Partición por persona 70/15/15 y tope de 300 ventanas por persona en train |
| fugas | manifiestos | `verificacion_fugas.json` | Comprueba persona, video, referencia, solapes, falsos y duplicados (dHash) |
| 01 | clips reales | 4 tipos de falso propios, con etiquetas exactas | La otra persona siempre es del mismo split; recodificación común |
| 02 | manifiestos | `informes.jsonl` | 3 redacciones por muestra en train |
| 03 | clips + referencias | un `.pt` por clip (+ `__aug<k>.pt` en train) | Recortes uint8 y audio int16; aumentación solo en train |
| 03b | clips reales de train | `datos/preentreno/codificadores.pt` | Tareas: sincronía audio-video e identidad de rostro y voz |
| 04 | entradas + informes | `salidas/<fecha>_<estrategia>/` | Early stopping con la pérdida de val; pesos por clase |
| 05 | modelo | `metricas_<split>.json` + matriz de confusión | Exactitud factual, alucinación, cobertura, ROUGE-L, por tipo de falso |
| 06 | todas las corridas | `comparacion_<split>.csv/.md/.png` | Tabla para la sección de resultados |

## La red (modelo.py), todo propio

- **CNN de rostro:** 5 bloques conv 3×3 + BatchNorm + GELU, sobre recortes de 96×96, aplicada a 16 imágenes.
- **CNN de boca:** 4 bloques, sobre recortes de 96×96.
- **CNN de audio:** espectrograma log-mel calculado en el código (STFT de 25 ms, 64 filtros mel) seguido de 4 bloques conv 2D.
- **Fusión y Transformer temporal:** la fusión de rostro, boca y audio va a un Transformer de 2 capas y 4 cabezas (d = 256).
- **2 tokens de referencia:** comparan, con las mismas CNN, la foto y la voz de referencia con el clip.
- **Decodificador Transformer:** 3 capas, con atención cruzada a los 18 tokens y vocabulario propio. El nombre de la persona se sustituye por `<nombre>` y se repone al final.
- **Cabeza auxiliar de 4 clases:** su pérdida pesa 0,2 y usa pesos por clase.

## Tipos de falso (fuente B, todos generados con código propio)

| Variante | Rostro | Audio | Labios | Persona reclamada |
|---|---|---|---|---|
| `rostro_pegado` | De otra persona, pegado: alineación de 5 puntos, color LAB y mezcla de Poisson | Original | Sincronizados con el audio | La dueña del rostro pegado |
| `voz_sustituida` | Original | Voz real de otra persona del mismo split | Desincronizados | La misma |
| `audio_desfasado` | Original | La misma voz desplazada 0,4–1,0 s | Desincronizados | La misma |
| `suplantacion_propia` | Pegado de otra persona | Audio de otra grabación de esa persona | Desincronizados | La otra persona |

Todos los clips, reales y falsos, pasan por la misma recodificación final (H.264 CRF 23, 25 fps),
para que el modelo no distinga reales de falsos por el códec.

## Deepfakes en circulación (fuente C, solo test)

Se guardan los clips en `datos/wild/` y se crea `datos/manifiesto_wild.csv` con las mismas
columnas que `manifiesto.csv` (`split = test`, `fuente = C`). La etiqueta va en `meta`, según
lo que reporta el verificador. El paso 02 los incorpora solo.

## Ética

Los falsos se generan solo para entrenar y evaluar el detector, con figuras públicas, y no se
publican ni se suben a ninguna plataforma. Este repositorio no contiene videos ni falsos.
