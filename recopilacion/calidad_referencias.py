"""Comprueba lectura y calidad de referencias, sin identificar rostros ni hablantes.

No modifica los medios ni las decisiones del revisor. El VAD estima presencia
de habla; no demuestra autenticidad, identidad ni sincronización labial.
"""
import json
import wave
from pathlib import Path

import cv2
import numpy as np

from archivos import read
from verificar_preparacion_75 import reference_version

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'data/revision_referencias'


def inspeccionar(folder, vad):
    errores = []
    fotos = []
    for name in ('ref_1.jpg', 'ref_2.jpg', 'ref_3.jpg'):
        path = folder / name
        image = cv2.imread(str(path)) if path.is_file() else None
        if image is None:
            errores.append(name + ': falta o no se puede leer')
            continue
        h, w = image.shape[:2]
        fotos.append(dict(archivo=name,ancho=w,alto=h))
        if min(h, w) < 32:
            errores.append(name + ': dimensión inferior a 32 píxeles')
    audio = {}
    try:
        with wave.open(str(folder / 'voz.wav'), 'rb') as wav:
            rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
            frames = wav.getnframes()
            audio.update(hz=rate,canales=channels,bits=width*8,segundos=frames/rate)
            if (rate, channels, width) != (16000, 1, 2):
                errores.append('Voz: se requiere PCM de 16 bits, mono a 16 kHz')
            else:
                signal = np.frombuffer(wav.readframes(frames),dtype='<i2').astype(np.float32)/32768
                if len(signal) != frames or not frames:
                    errores.append('Voz: audio vacío o truncado')
                else:
                    from filtrar import mascara_habla
                    rms = float(np.sqrt(np.mean(signal**2)))
                    saturation = float(np.mean(np.abs(signal) > .99))
                    speech = float(mascara_habla(folder/'voz.wav',vad).mean())
                    audio.update(rms=rms,fraccion_saturacion=saturation,fraccion_habla=speech)
                    if rms < .005: errores.append('Voz: volumen insuficiente')
                    if saturation > .01: errores.append('Voz: más de 1% de muestras saturadas')
                    if speech < .8: errores.append('Voz: menos de 80% de habla estimada')
            if not 2.9 <= frames/rate <= 3.1:
                errores.append('Voz: duración fuera del intervalo de 2,9 a 3,1 segundos')
    except (OSError, EOFError, wave.Error, ValueError) as exc:
        errores.append('Voz ilegible: ' + str(exc))
    return dict(fotos=fotos,audio=audio,errores=errores,apta_tecnicamente=not errores)


def comprobar_registro(registro, version):
    """Devuelve el bloqueo técnico; una aprobación manual no lo anula."""
    if not registro:
        return 'falta auditoría de calidad de la referencia'
    if registro.get('version_archivos') != version:
        return 'la auditoría de calidad corresponde a otros archivos'
    if registro.get('apta_tecnicamente') is not True or registro.get('errores'):
        return 'referencia con fallos técnicos: ' + '; '.join(registro.get('errores') or ['control incompleto'])
    audio = registro.get('audio', {})
    if audio.get('fraccion_habla', 0) < .8:
        return 'la referencia vocal no alcanza el mínimo de habla'
    return ''


def main():
    from filtrar import cargar_vad
    vad = cargar_vad()
    resultados = []
    for person in read(ROOT/'personas.csv'):
        pid = person['persona_id']
        row = dict(persona_id=pid,version_archivos=reference_version(pid),
                   **inspeccionar(ROOT/'data/referencias'/pid,vad))
        resultados.append(row)
        print(pid, 'OK técnico' if row['apta_tecnicamente'] else ' | '.join(row['errores']), flush=True)
    DEST.mkdir(parents=True,exist_ok=True)
    result = dict(version_formato=1,referencias=resultados,
                  alcance='Calidad de archivos; no certifica identidad, hablante ni autenticidad.')
    (DEST/'calidad_referencias.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Referencias técnicamente aptas:',sum(r['apta_tecnicamente'] for r in resultados),'/',len(resultados))


if __name__ == '__main__':
    main()
