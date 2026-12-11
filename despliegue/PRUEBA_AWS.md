# Prueba de Deepfake PerÃº con crÃ©ditos

La consola consultada muestra un plan gratuito, US$118,80 de crÃ©ditos y vencimiento del perÃ­odo el 23 de mayo de 2027. Son datos observados el 10 de diciembre de 2026; deben comprobarse otra vez antes del lanzamiento.

La [documentaciÃ³n de AWS](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/free-tier-plans.html) indica que el plan gratuito no incurre en cargos durante su uso. El plan de pago sÃ­ puede cobrar al agotarse los crÃ©ditos o por consumos no cubiertos. Esta prueba no cambia de plan ni utiliza servicios que exijan actualizarlo.

## ConfiguraciÃ³n propuesta para revisar

| Elemento | Valor |
|---|---|
| RegiÃ³n | us-east-2 |
| Sistema | Ubuntu Server 24.04 LTS estÃ¡ndar, x86_64; sin Ubuntu Pro ni Marketplace |
| Instancia | c7i-flex.large, 2 vCPU y 4 GiB; observada como apta para la capa gratuita |
| Precio de cÃ³mputo observado | US$0,08479 por hora, consumidos de crÃ©ditos elegibles |
| Disco raÃ­z | 16 GiB gp3, cifrado |
| Acceso administrativo | SSH Ãºnicamente desde la IP pÃºblica del operador, /32 |
| AplicaciÃ³n | Puerto 8000 solo en localhost; prueba mediante tÃºnel SSH |
| DuraciÃ³n | Apagado automÃ¡tico a los 120 minutos desde el inicio de la preparaciÃ³n |
| Datos | CÃ³digo y pesos del paquete sin medios ni tensores de entrada |

El cÃ³mputo de dos horas equivale aproximadamente a US$0,17 de crÃ©ditos; almacenamiento e IPv4 se calculan aparte. No es una tarifa universal ni un lÃ­mite de facturaciÃ³n. El apagado detiene el cÃ³mputo, pero el disco puede seguir consumiendo crÃ©ditos hasta que se retire. Una alerta de presupuesto no sustituye un corte de recursos.

## PreparaciÃ³n

`prueba_aws_ubuntu.sh` es el script de datos de usuario para una instancia nueva. Fija la versiÃ³n del cÃ³digo, verifica el SHA-256 del paquete, construye el contenedor CPU y genera una clave local para la demostraciÃ³n. No descarga el dataset ni publica el puerto de la aplicaciÃ³n. El script estÃ¡ preparado, pero aÃºn no se ha ejecutado ni comprobado en EC2.

La creaciÃ³n del par de claves y la regla de acceso SSH deben confirmarse antes de activarlos. No se requieren claves permanentes de la API de AWS. No se debe habilitar SSH desde `0.0.0.0/0`.

DespuÃ©s del arranque, revisar `/var/log/deepfake-peru-preparacion.log` y `docker ps`. Acceder mediante `ssh -L 8766:127.0.0.1:8000 ...` y abrir `http://127.0.0.1:8766`. Comprobar salud, carga del modelo y una prueba funcional antes de presentar el servidor como desplegado.

El apagado a las dos horas es deliberado para esta prueba. La publicaciÃ³n permanente con HTTPS se configura en una etapa posterior; no se confunde el tÃºnel privado con una URL pÃºblica para el profesor.

## Resultado de la prueba del 10 de diciembre de 2026

Se ejecutó la aplicación en EC2 y se accedió mediante un túnel SSH privado. La página y `/health` devolvieron HTTP 200; `/api/modelo` devolvió los metadatos del modelo con referencias y confirmó que estaba disponible el modelo de comparación. Sin la clave de la demostración, la API devolvió HTTP 401.

Ambos modelos realizaron inferencia en CPU con tensores sintéticos y produjeron cuatro probabilidades finitas cuya suma fue uno. Esta comprobación valida la ejecución del contenedor; no mide exactitud ni demuestra generalización a videos nuevos. No se transfirieron videos, fotos, voces ni el dataset a AWS.

Se verificaron una única regla SSH para la IP del operador, la aplicación enlazada a localhost y el apagado del sistema a los 120 minutos. El comportamiento de apagado de EC2 quedó en `stop`. El almacenamiento EBS permanece después de detener la instancia y sigue consumiendo créditos hasta retirarlo.

Las claves, direcciones de acceso y comprobantes de esta ejecución permanecen fuera de Git. La configuración pública contiene únicamente el procedimiento reproducible.
