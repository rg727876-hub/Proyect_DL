# Experimento ampliado con el dataset peruano

Se prepararon 404 ejemplos de entrenamiento y 88 de validación, procedentes de 64 IDs candidatos. Se conservaron fuera los 11 IDs de test.

Los dos modelos comparados completaron 50 épocas desde cero. En la versión corregida, la foto y la voz de referencia llegan también a la cabeza de clasificación; antes solo llegaban al decodificador de texto. El control heredado se conserva por separado y no se mezcla con esta comparación. La selección de cada mejor checkpoint usa la pérdida total de validación.

| Modelo y checkpoint | Exactitud val | Macro-F1 val |
|---|---:|---:|
| con referencias mejor | 0.6136 | 0.6057 |
| con referencias ultimo | 0.6023 | 0.6005 |
| sin referencias mejor | 0.6364 | 0.6291 |
| sin referencias ultimo | 0.6136 | 0.6126 |

Diferencia de macro-F1 entre los checkpoints seleccionados: -0.0234. Intervalo descriptivo por candidato: [-0.10905613703733927, 0.05518291232576955].

No se debe concluir que las referencias mejoran el sistema si los resultados no lo apoyan. El conjunto es pequeño, las cuatro variantes de una base están relacionadas y solo se usó una semilla.

Las clases representan intervenciones añadidas: base, intercambio facial, doblaje genérico y ambas. La fuente original y las referencias continúan provisionales. Las voces son sintéticas genéricas, no imitaciones de los artistas.

Las métricas antiguas de 32 entradas no son directamente comparables con esta validación ampliada. La descripción de la web es una plantilla basada en la predicción; no se presenta como un informe libre validado.

Se añade un diagnóstico con la voz genérica carlfm, no usada para entrenar. Reutiliza las imágenes de validación y mantiene Piper como familia del generador; no es un test independiente ni se usa para seleccionar checkpoints. Los resultados de ambos modelos se guardan en voz_no_vista_*.json.

Curvas, historias completas, matrices de confusión e intervalos se conservan en esta carpeta. El test permanece reservado para un protocolo final con referencias y etiquetas revisadas.
