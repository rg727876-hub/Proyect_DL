# Prueba de Deepfake Perú con créditos

La consola consultada muestra un plan gratuito, US$118,80 de créditos y vencimiento del período el 23 de mayo de 2027. Son datos observados el 10 de diciembre de 2026; deben comprobarse otra vez antes del lanzamiento.

La [documentación de AWS](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html) indica que el plan gratuito no incurre en cargos durante su uso. El plan de pago sí puede cobrar al agotarse los créditos o por consumos no cubiertos. Esta prueba no cambia de plan ni utiliza servicios que exijan actualizarlo.

## Configuración propuesta para revisar

| Elemento | Valor |
|---|---|
| Región | us-east-2 |
| Sistema | Ubuntu Server 24.04 LTS estándar, x86_64; sin Ubuntu Pro ni Marketplace |
| Instancia | c7i-flex.large, 2 vCPU y 4 GiB; observada como apta para la capa gratuita |
| Precio de cómputo observado | US$0,08479 por hora, consumidos de créditos elegibles |
| Disco raíz | 16 GiB gp3, cifrado |
| Acceso administrativo | SSH únicamente desde la IP pública del operador, /32 |
| Aplicación | Puerto 8000 solo en localhost; prueba mediante túnel SSH |
| Duración | Apagado automático a los 120 minutos desde el inicio de la preparación |
| Datos | Código y pesos del paquete sin medios ni tensores de entrada |

El cómputo de dos horas equivale aproximadamente a US$0,17 de créditos; almacenamiento e IPv4 se calculan aparte. No es una tarifa universal ni un límite de facturación. El apagado detiene el cómputo, pero el disco puede seguir consumiendo créditos hasta que se retire. Una alerta de presupuesto no sustituye un corte de recursos.

## Preparación

`prueba_aws_ubuntu.sh` es el script de datos de usuario para una instancia nueva. Fija la versión del código, verifica el SHA-256 del paquete, construye el contenedor CPU y genera una clave local para la demostración. No descarga el dataset ni publica el puerto de la aplicación. El procedimiento se ejecutó y comprobó en EC2; las verificaciones se detallan más abajo.

El propietario autorizó la clave SSH y la regla de acceso desde su IP antes de activarlas. No se requieren claves permanentes de la API de AWS. No se debe habilitar SSH desde `0.0.0.0/0`.

Después del arranque, revisar `/var/log/deepfake-peru-preparacion.log` y `docker ps`. Acceder mediante `ssh -L 8766:127.0.0.1:8000 ...` y abrir `http://127.0.0.1:8766`. Comprobar salud, carga del modelo y una prueba funcional antes de presentar el servidor como desplegado.

El apagado a las dos horas es deliberado para esta prueba. Para compartir la prueba se utiliza CloudFront con un certificado HTTPS administrado por AWS. El enlace público también deja de permitir análisis cuando se apaga EC2.

## Resultado de la prueba del 10 de diciembre de 2026

Se ejecutó la aplicación en EC2 y se accedió mediante un túnel SSH privado. La página y `/health` devolvieron HTTP 200; `/api/modelo` devolvió los metadatos del modelo con referencias y confirmó que estaba disponible el modelo de comparación. Sin la clave de la demostración, la API devolvió HTTP 401.

Ambos modelos realizaron inferencia en CPU con tensores sintéticos y produjeron cuatro probabilidades finitas cuya suma fue uno. Esta comprobación valida la ejecución del contenedor; no mide exactitud ni demuestra generalización a videos nuevos. No se transfirieron videos, fotos, voces ni el dataset a AWS.

Se verificaron una única regla SSH para la IP del operador, la aplicación enlazada a localhost y el apagado del sistema a los 120 minutos. El comportamiento de apagado de EC2 quedó en `stop`. El almacenamiento EBS permanece después de detener la instancia y sigue consumiendo créditos hasta retirarlo.

Las claves, direcciones de acceso y comprobantes de esta ejecución permanecen fuera de Git. La configuración pública contiene únicamente el procedimiento reproducible.

## Acceso público para la demostración

`publicar_cloudfront.py` crea una distribución de CloudFront sobre la instancia existente, después de comprobar que la cuenta conserva el plan gratuito activo y créditos disponibles. No actualiza el plan de la cuenta ni contrata una suscripción mensual de CloudFront. Se utiliza la modalidad por consumo, sujeta a las condiciones del Free Tier y de los créditos.

Los visitantes acceden por HTTPS con el certificado del dominio de CloudFront. Entre CloudFront y EC2 se usa HTTP por la red de AWS; el puerto de origen solo admite la lista administrada de direcciones de CloudFront. Nginx comprueba además una cabecera secreta antes de reenviar las solicitudes a la aplicación en localhost. El puerto SSH conserva la regla de IP del operador.

La política de caché es `Managed-CachingDisabled`. La política de solicitudes reenvía la autorización de la demostración, y la API exige la clave también desde el enlace público. No se publican el dataset ni los archivos temporales de los usuarios.

El apagado de las dos horas se mantiene. CloudFront permanece configurado, pero no puede realizar análisis con EC2 detenido. Para otra sesión será necesario iniciar la instancia, programar un nuevo apagado y comprobar la dirección de origen; no se reservó una IP elástica.

### Verificación del enlace público

El 10 de diciembre de 2026 se comprobó el certificado HTTPS desde un cliente externo a EC2 y se abrió la página en el navegador. La página, `/health` y `/api/modelo` con clave respondieron HTTP 200. La API sin clave respondió HTTP 401 y un POST sin los archivos obligatorios respondió HTTP 422. El modelo de comparación siguió disponible. Después de crear la distribución se volvió a comprobar `FREE ACTIVE` en la cuenta. Los identificadores y la clave de esta sesión se conservan solamente en los comprobantes locales excluidos de Git.
