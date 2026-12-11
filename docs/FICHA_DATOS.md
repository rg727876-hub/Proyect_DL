# Ficha de datos del piloto peruano

## Propósito y composición

Estudiar intervenciones audiovisuales sobre grabaciones asociadas a figuras públicas peruanas. El inventario reúne 75 IDs candidatos y 3 921 clips; 3 885 pasan controles técnicos y 36 quedan excluidos. Los IDs no equivalen a identidades verificadas. La selección neuronal produjo 123 bases de 64 candidatos, con cuatro condiciones por base: 492 ejemplos, 404 train y 88 val. Cada clase aporta 101 train y 22 val.

## Procedencia y etiquetas

Cada base conserva fuente, intervalo y huellas SHA-256. InSwapper añade intercambio facial y Piper genera doblaje con voces genéricas; no se clona la voz del artista. La etiqueta documenta la intervención añadida y no la autenticidad del original. Las transcripciones de apoyo no tienen revisión humana completa. Los modelos externos se registran por versión y huella.

## Particiones y fuga

El inventario separa 53 candidatos train, 11 val y 11 test. El experimento no utiliza los 11 de test. Original y variantes permanecen juntos; donante y objetivo pertenecen a la misma partición. Se comprueban videos fuente y referencias independientes. Estas comprobaciones no descartan asignaciones erróneas de identidad ni duplicados semánticos.

## Revisión y acceso

75 referencias tienen controles técnicos vigentes, pero existen 0 aprobaciones humanas importadas y 34 fichas con alertas pendientes. No presentar la base como totalmente validada. Los paneles locales permiten revisar fuente, persona atribuida, habla, fotografía, independencia y permisos; una aprobación debe contener evidencia y responsable, no ser inferida automáticamente por una puntuación.

Los medios no están incluidos en Git. La disponibilidad pública de una fuente no acredita permiso para redistribuirla. Antes de difusión externa del conjunto deben documentarse las condiciones de uso y los permisos aplicables; no se ofrece una licencia general sobre material de terceros.

## Cobertura y límites

Figuras públicas y clips de habla no representan todas las regiones, idiomas, edades ni condiciones del Perú. No se infieren atributos sensibles para completar metadatos. La siguiente evaluación debe registrar condiciones observables de captura y reportar tamaños de grupos antes de comparar errores. Una referencia incorrecta puede perjudicar al modelo con referencias.

## Plan de evaluación final

Revisar fuentes y referencias; fijar hiperparámetros con train/val; comparar varias semillas; congelar el protocolo y los pesos; evaluar una sola vez el test reservado. Las pruebas con generadores no vistos deben mantener fuentes y personas separadas de entrenamiento. Informar errores y resultados desfavorables.

Inspiración documental: [Datasheets for Datasets](https://arxiv.org/abs/1803.09010). Evidencia local: `auditoria_base.json`, `auditoria_lote.json`, `resumen_datos.json` y `seleccion_bases.json` en [resultados](resultados/ampliacion_peruana/).
