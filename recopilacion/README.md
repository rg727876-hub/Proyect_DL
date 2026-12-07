# Preparación y revisión de datos

Esta carpeta conserva los scripts del repositorio de origen y las herramientas locales de revisión. Los datos candidatos están separados del directorio de entrenamiento activo.

## Estado

75 personas y 3.868 clips candidatos. Los archivos pasan lectura y audio y los encuadres señalados están corregidos. Persisten 34 referencias con alertas, etiquetas pendientes y un déficit mínimo de 53 candidatos para ocho personas de evaluación. La calidad técnica no confirma identidad ni autenticidad.

## Revisar y exportar

Abre `data/revision_referencias/revisar_referencias.html` y `data/preparacion_75/revision_completa_clips.html`. En el segundo panel están todos los clips. Revisa las grabaciones fuente, documenta la evidencia y exporta ambos CSV y sus copias JSON. Una aceptación de clip exige las cinco comprobaciones individuales y evidencia de procedencia y autenticidad. No se acepta en bloque por el título.

Desde esta carpeta:

```powershell
& ..\.venv\Scripts\python.exe exportar_dataset75_validado.py --verificar --revision-referencias "C:\ruta\revision_humana_referencias.csv" --revision-clips "C:\ruta\revision_clips.csv"
& ..\.venv\Scripts\python.exe exportar_dataset75_validado.py --exportar --revision-referencias "C:\ruta\revision_humana_referencias.csv" --revision-clips "C:\ruta\revision_clips.csv"
```

Solo se crea `data/dataset75_validado` cuando pasan los controles de revisiones, versiones, lectura, cobertura y separación de fuentes. Se exige un mínimo operativo de 20 clips aceptados por persona de validación y prueba. Las variantes controladas necesitan su propia revisión antes de entrenar.

## Comprobaciones

```powershell
& ..\.venv\Scripts\python.exe auditar_etiquetas_75.py
& ..\.venv\Scripts\python.exe verificar_preparacion_75.py
& ..\.venv\Scripts\python.exe verificar_revision_datos.py
```

`verificar_revision_datos.py` usa fixtures temporales, sin aprobar personas reales. Los hashes detectan duplicados exactos; no detectan todas las republicaciones recodificadas.

## Material conservado

Se copiaron clips candidatos, tres fotos y una voz por persona, contextos de revisión, modelos de recorte y metadatos. Las entrevistas completas y sus respaldos permanecen en la carpeta anterior. Los scripts de descarga del repositorio se conservan para ampliar fuentes; las rutas `data/raw/` de los metadatos describen archivos que no se copiaron a esta versión.

Los archivos Word de `docs/` proceden del repositorio y no se han actualizado al estado de la ampliación. El estado actual está en el README principal y en los controles de datos.
