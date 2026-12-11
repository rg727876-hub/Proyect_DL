# Demostración en un servidor

El entrenamiento se realiza en la RTX 5060 local. El servidor solo carga los pesos y hace inferencia en CPU; no necesita almacenar el dataset ni disponer de una GPU.

## Estado

La aplicación se comprobó en Windows con pesos reales y una carga completa de video, foto y voz. Los archivos de Docker están preparados; en este equipo no hay Docker instalado, por lo que la imagen Linux todavía debe construirse y probarse. Preparar estos archivos no crea una instancia ni publica una URL en AWS.

## Modelo que debe copiarse

Exportar un experimento que ya tenga sus evaluaciones guardadas:

```powershell
.venv\Scripts\python.exe -m aplicacion.exportar_modelo --lote RUTA_DEL_EXPERIMENTO --destino RUTA_NUEVA_DEL_MODELO --con-ejemplos
```

La carpeta resultante incluye `modelo.pt`, vocabulario, configuración, detector de recorte y manifiesto SHA-256. Los ejemplos son opcionales y contienen entradas de validación preparadas. No incluye videos originales ni herramientas de generación. Usar únicamente paquetes propios.

Para la comparación incluida en Compose, exportar el lote principal a `con_referencias/` y su subexperimento `ablacion_sin_referencias/` a `sin_referencias/`, dentro de una misma carpeta de modelos. También puede utilizarse el paquete de pesos sin medios preparado para la entrega. Cada subcarpeta debe conservar su propio manifiesto.

## Ejecución con Docker Compose

1. Copiar el repositorio y el modelo exportado a una máquina Linux x86_64 con Docker y Compose. Reservar inicialmente 2 CPU, 4 GB de RAM y disco suficiente para construir la imagen; la aplicación tiene un límite de memoria de 2 GB que debe comprobarse en ese servidor.
2. Copiar `despliegue/.env.example` a `despliegue/.env`. Completar `MODELOS_LOCAL` con la ruta absoluta de la carpeta que contiene ambos modelos y `APP_TOKEN` con una clave privada de la demostración. No utilizar credenciales de AWS como clave de la aplicación.
3. Desde `despliegue/`, ejecutar:

```bash
docker compose --env-file .env up -d --build
docker compose ps
curl http://127.0.0.1:8000/health
docker compose logs --tail 40 demo
```

4. Abrir la página mediante un túnel SSH desde tu computadora:

```bash
ssh -i CLAVE_EXISTENTE.pem -L 8765:127.0.0.1:8000 ubuntu@IP_DEL_SERVIDOR
```

Visitar `http://127.0.0.1:8765` e introducir la clave de la demostración. El contenedor solo escucha en la interfaz local del servidor. El puerto 8000 no debe abrirse a Internet para esta modalidad.

5. Probar los cuatro ejemplos, una carga nueva y un archivo inválido. Revisar que el servicio permanezca saludable y que no se guarden los archivos de los usuarios. Los registros del contenedor se limitan a dos archivos de 5 MB.

## Adaptación a AWS

En la sesión de consola de esta cuenta se observaron créditos disponibles, pero eso no garantiza que cualquier tipo de instancia sea elegible ni que el despliegue no consuma saldo. Antes de crear recursos debe comprobarse la región, el tipo de instancia permitido, el almacenamiento, la dirección IPv4 y la duración prevista. [Precios de EC2](https://aws.amazon.com/ec2/pricing/).

Para la primera demostración basta una instancia CPU x86_64 con la memoria indicada y acceso SSH limitado a tu IP. Usar una clave de conexión existente; no se requieren claves permanentes de AWS dentro del código ni en el contenedor. La [guía de conexión de EC2](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/connect-to-linux-instance.html) detalla el acceso por SSH y la transferencia de archivos.

Para compartir un enlace público con el profesor hace falta configurar HTTPS y acceso controlado antes de abrir la aplicación. La configuración incluida está destinada a una demostración privada por túnel. No sustituir `127.0.0.1` por `0.0.0.0` sin preparar esa publicación.

Al terminar, detener la aplicación con `docker compose down` y detener o eliminar los recursos de la demostración en AWS según corresponda. Una instancia detenida puede seguir generando cargos de almacenamiento; revisar también volúmenes y direcciones reservadas. No hay recursos creados por estos archivos.
