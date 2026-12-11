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

`prueba_aws_ubuntu.sh` es el script de datos de usuario para una instancia nueva. Fija la versión del código, verifica el SHA-256 del paquete, construye el contenedor CPU y genera una clave local para la demostración. No descarga el dataset ni publica el puerto de la aplicación. El script está preparado, pero aún no se ha ejecutado ni comprobado en EC2.

La creación del par de claves y la regla de acceso SSH deben confirmarse antes de activarlos. No se requieren claves permanentes de la API de AWS. No se debe habilitar SSH desde `0.0.0.0/0`.

Después del arranque, revisar `/var/log/deepfake-peru-preparacion.log` y `docker ps`. Acceder mediante `ssh -L 8766:127.0.0.1:8000 ...` y abrir `http://127.0.0.1:8766`. Comprobar salud, carga del modelo y una prueba funcional antes de presentar el servidor como desplegado.

El apagado a las dos horas es deliberado para esta prueba. La publicación permanente con HTTPS se configura en una etapa posterior; no se confunde el túnel privado con una URL pública para el profesor.
