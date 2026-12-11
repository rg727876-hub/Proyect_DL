#!/usr/bin/env bash
# Datos de usuario de EC2. Solo para una instancia NUEVA Ubuntu 24.04 x86_64.
# No crea recursos AWS ni cambia planes: configura la instancia donde se ejecute.
set -euo pipefail
umask 077

source /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 && "$(uname -m)" == x86_64 ]] || {
  echo 'Esta prueba requiere Ubuntu 24.04 x86_64.' >&2; exit 1;
}

# LÃƒÂ­mite temporal desde el arranque, tambiÃƒÂ©n si falla la preparaciÃƒÂ³n.
shutdown -h +120
exec > >(tee -a /var/log/deepfake-peru-preparacion.log) 2>&1
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y docker.io git python3-venv unzip ca-certificates openssl
systemctl enable --now docker

BASE=/opt/deepfake-peru
mkdir -p "$BASE/app" "$BASE/modelos"
cd "$BASE/app"
git init
git remote add origin https://github.com/rg727876-hub/Proyect_DL.git
git fetch --depth 1 origin 88d7fc63fc708d2d3ca3b50d37cfac4dfaf23225
git checkout --detach FETCH_HEAD

python3 -m venv "$BASE/descarga"
"$BASE/descarga/bin/pip" install --no-cache-dir gdown==5.2.0
"$BASE/descarga/bin/gdown" 1WTsr1jzKMGHVw5C2qD09M7XerQiyOOnn -O "$BASE/modelos.zip"
echo 'ceae04ddf0bd4fcc5cc7b0cda12d57f7636e97472ffce599167faab6123edb16  /opt/deepfake-peru/modelos.zip' | sha256sum -c -
unzip -q "$BASE/modelos.zip" -d "$BASE/modelos"
chmod -R a+rX "$BASE/modelos/PESOS_PERU_AMPLIADO"

APP_TOKEN=$(openssl rand -hex 24)
printf 'APP_TOKEN=%s\nMODELO_DIR=/modelos/con_referencias\nMODELO_BASE_DIR=/modelos/sin_referencias\n' "$APP_TOKEN" > "$BASE/entorno.env"
unset APP_TOKEN
chmod 600 "$BASE/entorno.env"

docker build -t deepfake-peru:prueba -f despliegue/Dockerfile .
docker run -d --name deepfake-peru --restart unless-stopped \
  --publish 127.0.0.1:8000:8000 --env-file "$BASE/entorno.env" \
  --mount "type=bind,src=$BASE/modelos/PESOS_PERU_AMPLIADO,dst=/modelos,readonly" \
  --read-only --tmpfs /tmp:rw,noexec,nosuid,size=536870912 \
  --cap-drop ALL --security-opt no-new-privileges:true \
  --memory 2g --cpus 2 --pids-limit 128 \
  --log-driver json-file --log-opt max-size=5m --log-opt max-file=2 \
  deepfake-peru:prueba

echo 'PreparaciÃƒÂ³n finalizada. La aplicaciÃƒÂ³n escucha solo en 127.0.0.1:8000.'
echo 'Usar un tÃƒÂºnel SSH para la prueba. La clave estÃƒÂ¡ en /opt/deepfake-peru/entorno.env (solo root).'
