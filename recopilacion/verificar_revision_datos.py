"""Prueba los controles del exportador con archivos sintéticos temporales, sin datos personales."""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import exportar_dataset75_validado as exporter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'entrenamiento'))
from validacion_dataset import comprobar_paquete


def main():
    checks=[]
    with tempfile.TemporaryDirectory(prefix='g7_control_sintetico_') as folder:
        root=Path(folder);prep=root/'data/preparacion_75';prep.mkdir(parents=True)
        people=[];manifest=[];reviews=[];references=[];plan=[];media=[]
        for n,split in enumerate(['train','val','test']):
            pid='sintetico_'+str(n);cid=pid+'_clip';path=prep/(cid+'.mp4')
            path.write_bytes(('fixture_sintetica_sin_video_'+str(n)).encode())
            people.append(dict(persona_id=pid,nombre='Prueba sintética'))
            plan.append(dict(persona_id=pid,split_propuesto=split))
            manifest.append(dict(clip_id=cid,persona_id_candidata=pid,split_propuesto=split,archivo=path.relative_to(root).as_posix(),video_id='fuente_'+str(n),inicio_s=0,fin_s=2))
            reviews.append(dict(clip_id=cid,persona_id_candidata=pid,estado_revision='aceptado',etiqueta='real',version_video=exporter.sha(path),evidencia_autenticidad='Fixture sintética; no es una aprobación de material real',sincronia_labial_verificada='False',sincronia_labial='no_verificada',**{key:'True' for key in exporter.CLIP_CHECKS}))
            references.append(dict(persona_id=pid,estado_revision='Referencia aceptada tras revisión',rostro_comprobado='True',voz_comprobada='True',fuentes_independientes='True',version_archivos='version_sintetica'))
            ref=root/'data/referencias'/pid;ref.mkdir(parents=True);(ref/'ref_1.jpg').write_bytes(b'fixture')
            stat=path.stat();media.append(dict(clip_id=cid,bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,lectura_ok=True,encuadre_revisar=False))
        exporter.write(prep/'particion_propuesta.csv',plan)
        exporter.write(root/'data/videos_referencia.csv',[dict(video_id='referencia_sintetica')])
        quality_folder=root/'data/revision_referencias';quality_folder.mkdir()
        quality_path=quality_folder/'calidad_referencias.json'
        quality=[dict(persona_id=p['persona_id'],version_archivos='version_sintetica',apta_tecnicamente=True,errores=[],audio=dict(fraccion_habla=1.0)) for p in people]
        (prep/'validacion_medios_resumen.json').write_text(json.dumps(dict(archivos_con_fallo=[],clips_nuevos_con_encuadre_para_revisar=[])))
        def save():
            quality_path.write_text(json.dumps(dict(referencias=quality)))
            exporter.write(prep/'refs.csv',references);exporter.write(prep/'clips.csv',reviews)
            (prep/'validacion_medios.jsonl').write_text('\n'.join(json.dumps(row) for row in media))
        target=root/'data/paquete_sintetico'
        with patch.object(exporter,'ROOT',root),patch.object(exporter,'PREP',prep),patch.object(exporter,'reference_version',return_value='version_sintetica'):
            def reject(name):
                save()
                try:exporter.export(people,manifest,prep/'refs.csv',prep/'clips.csv',target,1,verify_only=True)
                except ValueError:pass
                else:raise AssertionError('Se aceptó un caso inválido: '+name)
                assert not target.exists();checks.append(name)
            references[0]['estado_revision']='Pendiente';reject('referencia pendiente');references[0]['estado_revision']='Referencia aceptada tras revisión'
            quality[0]['version_archivos']='obsoleta';reject('auditoría de referencia obsoleta');quality[0]['version_archivos']='version_sintetica'
            quality[0]['apta_tecnicamente']=False;quality[0]['errores']=['voz ilegible'];reject('referencia aprobada con fallo técnico');quality[0]['apta_tecnicamente']=True;quality[0]['errores']=[]
            quality[0]['audio']['fraccion_habla']=0.;reject('referencia sin habla pese a aprobación');quality[0]['audio']['fraccion_habla']=1.
            absent=quality.pop();reject('falta auditoría de una referencia');quality.append(absent)
            for key in exporter.CLIP_CHECKS:
                reviews[0][key]='False';reject('comprobación incompleta: '+key);reviews[0][key]='True'
            evidence='Evidencia sintética; fuente "de prueba"\nComprobación en otra línea'
            reviews[0]['evidencia_autenticidad']='';reject('falta evidencia');reviews[0]['evidencia_autenticidad']=evidence
            fingerprint=reviews[0]['version_video'];reviews[0]['version_video']='obsoleto';reject('cambió el video');reviews[0]['version_video']=fingerprint
            timestamp=media[0]['mtime_ns'];media[0]['mtime_ns']=0;reject('control técnico obsoleto');media[0]['mtime_ns']=timestamp
            media[0]['encuadre_revisar']=True;reject('clip con encuadre ambiguo');media[0]['encuadre_revisar']=False
            video=manifest[1]['video_id'];manifest[1]['video_id']=manifest[0]['video_id'];reject('fuente compartida entre particiones');manifest[1]['video_id']=video
            source=prep/(manifest[1]['clip_id']+'.mp4');original=source.read_bytes();source.write_bytes((prep/(manifest[0]['clip_id']+'.mp4')).read_bytes())
            reviews[1]['version_video']=exporter.sha(source);stat=source.stat();media[1].update(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
            reject('archivo idéntico entre particiones')
            source.write_bytes(original);reviews[1]['version_video']=exporter.sha(source);stat=source.stat();media[1].update(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)
            save();result=exporter.export(people,manifest,prep/'refs.csv',prep/'clips.csv',target,1,verify_only=True)
            assert result['apto_exportar_base'] and not target.exists();checks.append('verificación válida sin copiar archivos')
            exporter.export(people,manifest,prep/'refs.csv',prep/'clips.csv',target,1)
            assert len(exporter.read(target/'manifest.csv'))==3
            assert json.loads((target/'trazabilidad.json').read_text(encoding='utf-8'))['personas']==3
            assert exporter.read(target/'manifest.csv')[0]['evidencia_autenticidad']==evidence
            checks.append('paquete sintético válido conserva evidencia')
            assert comprobar_paquete(target)['clips']==3
            checks.append('importador acepta paquete íntegro')
            for relative in ['manifest.csv','referencias/sintetico_0/ref_1.jpg','clips/train/sintetico_0/sintetico_0_clip.mp4']:
                path=target/relative;original=path.read_bytes();path.write_bytes(original+b'alterado')
                try:comprobar_paquete(target)
                except ValueError:pass
                else:raise AssertionError('El importador aceptó un archivo alterado: '+relative)
                path.write_bytes(original);checks.append('importador rechaza alteración: '+relative)
    result=dict(correcto=True,comprobaciones=checks,material_personal_usado=False,entrenamiento_ejecutado=False)
    dest=Path(__file__).resolve().parent/'data/preparacion_75/prueba_revision_datos.json'
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('OK:',len(checks),'comprobaciones; sin aprobar ni entrenar datos reales.')


if __name__=='__main__':main()
