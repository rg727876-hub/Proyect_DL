"""Recorta una voz candidata de su fuente registrada, sin aprobar al hablante.

El VAD se repite sobre cada recorte aislado: su resultado sobre una grabación
larga puede variar al reiniciar el estado en una ventana de tres segundos.
"""
import argparse
import csv
import datetime
import hashlib
import json
import shutil
import tempfile
import wave
from pathlib import Path

import numpy as np

from archivos import read
from filtrar import cargar_vad, mascara_habla
from verificar_preparacion_75 import reference_version

ROOT=Path(__file__).resolve().parent


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--persona',required=True)
    parser.add_argument('--fuente-wav',type=Path,required=True)
    parser.add_argument('--video-id',required=True)
    parser.add_argument('--aplicar',action='store_true')
    args=parser.parse_args()
    metadata=ROOT/'data/videos_referencia.csv'
    rows=read(metadata)
    matched=[r for r in rows if r['persona_id']==args.persona]
    if len(matched)!=1 or matched[0]['video_id']!=args.video_id:
        raise SystemExit('La fuente no coincide con el video de referencia registrado.')
    if any(r['video_id']==args.video_id for r in read(ROOT/'data/preparacion_75/manifiesto_provisional.csv')):
        raise SystemExit('El video fuente también se usa como consulta; no se modificó nada.')
    row=matched[0]
    with wave.open(str(args.fuente_wav),'rb') as wav:
        if (wav.getnchannels(),wav.getsampwidth(),wav.getframerate())!=(1,2,16000):
            raise SystemExit('La fuente debe ser WAV PCM de 16 bits, mono a 16 kHz.')
        source=wav.readframes(wav.getnframes())
    signal=np.frombuffer(source,dtype='<i2')
    vad=cargar_vad()
    mask=mascara_habla(args.fuente_wav,vad)
    prefix=np.r_[0,np.cumsum(mask,dtype=np.int64)]
    starts=[s for s in range(0,len(signal)-48000+1,4000) if (prefix[s+48000]-prefix[s])/48000 >= .8]
    old_start=float(row.get('voz_inicio_s') or 0)
    starts.sort(key=lambda s:abs(s/16000-old_start))
    tested=[]
    with tempfile.TemporaryDirectory(prefix='g7_voz_candidata_') as temp:
        candidate=Path(temp)/'voz.wav';chosen=None
        for start in starts:
            clip=signal[start:start+48000]
            with wave.open(str(candidate),'wb') as wav:
                wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(clip.tobytes())
            speech=float(mascara_habla(candidate,vad).mean())
            values=clip.astype(np.float32)/32768
            rms=float(np.sqrt(np.mean(values**2)))
            saturation=float(np.mean(np.abs(values)>.99))
            tested.append(dict(inicio_s=start/16000,fraccion_habla_aislada=speech,rms=rms,saturacion=saturation))
            if speech>=.8 and rms>=.005 and saturation<=.01:
                nearby=[]
                for shift in (-4000,-2000,2000,4000):
                    offset=start+shift
                    if offset<0 or offset+48000>len(signal):continue
                    with wave.open(str(candidate),'wb') as wav:
                        wav.setparams((1,2,16000,0,'NONE','not compressed'))
                        wav.writeframes(signal[offset:offset+48000].tobytes())
                    nearby.append(float(mascara_habla(candidate,vad).mean()))
                tested[-1]['fracciones_habla_recortes_vecinos']=nearby
                # Evitar elegir un borde que solo hace pasar el detector en un recorte.
                if len(nearby)==4 and min(nearby)>=.8:
                    chosen=tested[-1]
                    with wave.open(str(candidate),'wb') as wav:
                        wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(clip.tobytes())
                    break
        if chosen is None:raise SystemExit('No se encontró un recorte que pase el VAD aislado; archivos intactos.')
        record=dict(persona_id=args.persona,video_id=args.video_id,
                    fuente_url='https://www.youtube.com/watch?v='+args.video_id,
                    fuente_wav_sha256=sha(args.fuente_wav),fuente_wav_original=str(args.fuente_wav.resolve()),
                    intervalo=chosen,intervalos_comprobados=tested,voz_nueva_sha256=sha(candidate),
                    hablante_confirmado=False,autenticidad_confirmada=False,
                    alcance='Corrección técnica de una voz candidata; pendiente comprobar al hablante y la fuente.')
        if not args.aplicar:
            print(json.dumps(record,ensure_ascii=False,indent=2));return
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        backup=ROOT/'data/revision_referencias/respaldos'/args.persona/stamp
        backup.mkdir(parents=True,exist_ok=False)
        folder=ROOT/'data/referencias'/args.persona
        record['version_anterior']=reference_version(args.persona)
        shutil.copy2(folder/'voz.wav',backup/'voz_anterior.wav')
        shutil.copy2(metadata,backup/'videos_referencia_anterior.csv')
        # Una nueva voz invalida el contexto audiovisual del intervalo anterior.
        context=ROOT/'data/revision_referencias'/f'{args.persona}_contexto.mp4'
        if context.exists():
            shutil.copy2(context,backup/'contexto_anterior.mp4')
        shutil.copy2(candidate,folder/'voz.wav')
        row['voz_inicio_s']=str(chosen['inicio_s'])
        row['voz_ratio_habla']=str(round(chosen['fraccion_habla_aislada'],6))
        row['verificar_manual']='1'
        row['notas']+=' | Voz candidata recortada de la fuente registrada; VAD aislado >= 0.8. Hablante y autenticidad pendientes. Trazabilidad: '+backup.relative_to(ROOT).as_posix()
        with metadata.open('w',encoding='utf-8-sig',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        if context.exists():context.unlink()  # La copia anterior permanece en el respaldo.
        record.update(version_nueva=reference_version(args.persona),respaldo=str(backup))
        (backup/'correccion.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        (ROOT/'data/revision_referencias'/f'{args.persona}_correccion_voz.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
