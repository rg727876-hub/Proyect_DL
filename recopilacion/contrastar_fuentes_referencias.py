"""Contrasta títulos y publicadores mediante oEmbed público, sin descargar videos.

Un enlace accesible no confirma la identidad del participante ni la autenticidad
del material. No escribe aceptaciones ni cambia las fuentes heredadas.
"""
import argparse
import concurrent.futures
import datetime
import html
import json
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path

from archivos import read

ROOT = Path(__file__).resolve().parent
DEST = ROOT/'data/revision_referencias'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--usar-consulta-guardada',action='store_true',help='Regenera el informe sin volver a consultar la red; conserva la fecha de la consulta.')
    args=parser.parse_args()
    references={r['persona_id']:r for r in read(ROOT/'data/videos_referencia.csv')}
    quality_path=DEST/'calidad_referencias.json'
    quality={r['persona_id']:r for r in json.loads(quality_path.read_text(encoding='utf-8'))['referencias']}
    previous={r['persona_id']:r for r in json.loads((DEST/'resumen.json').read_text(encoding='utf-8'))}
    notes_path=DEST/'observaciones_fuente.json'
    notes=json.loads(notes_path.read_text(encoding='utf-8')) if notes_path.exists() else {}
    stopped=threading.Event()

    def check(person):
        pid=person['persona_id'];vid=references.get(pid,{}).get('video_id','')
        row=dict(persona_id=pid,nombre_candidato=person['nombre'],video_id=vid,
                 fuente='https://www.youtube.com/watch?v='+vid,consulta_completada=False)
        if not re.fullmatch(r'[A-Za-z0-9_-]{11}',vid):
            return dict(row,error='Identificador de fuente ausente o inválido')
        if stopped.is_set():return dict(row,error='Consulta suspendida por restricción del proveedor')
        try:
            endpoint='https://www.youtube.com/oembed?url='+row['fuente']+'&format=json'
            with urllib.request.urlopen(endpoint,timeout=15) as response:
                info=json.load(response)
            row.update(consulta_completada=True,titulo=info.get('title',''),
                       publicador=info.get('author_name',''),canal_url=info.get('author_url',''))
        except urllib.error.HTTPError as exc:
            if exc.code in (403,429):stopped.set()
            row['error']='HTTP '+str(exc.code)+'; no se reintentó ni se eludió la restricción'
        except (OSError,ValueError) as exc:
            row['error']=type(exc).__name__+': '+str(exc)
        return row

    if args.usar_consulta_guardada:
        result=json.loads((DEST/'procedencia_actual.json').read_text(encoding='utf-8'))
        results=result['fuentes']
        active=read(ROOT/'personas.csv')
        if len(results)!=len(active) or len({r['persona_id'] for r in results})!=len(results) or any(references.get(r['persona_id'],{}).get('video_id')!=r['video_id'] for r in results):
            raise SystemExit('Las fuentes cambiaron; hace falta una nueva consulta pública.')
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results=list(pool.map(check,read(ROOT/'personas.csv')))
        result=dict(fecha_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                metodo='oEmbed público de YouTube; solo título y publicador',
                alcance='No confirma quién aparece o habla, ni autenticidad o permiso de uso.',fuentes=results)
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/'procedencia_actual.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    cards=[]
    for r in results:
        pid=r['persona_id'];q=quality.get(pid,{})
        alert=previous.get(pid,{}).get('observaciones','')
        text=('Lectura y audio: pasan los controles técnicos.' if q.get('apta_tecnicamente') else 'Bloqueo técnico: '+'; '.join(q.get('errores',[])))
        source_status='Título y publicador recuperados.' if r['consulta_completada'] else r.get('error','Consulta pendiente')
        content=[pid+' — '+r['nombre_candidato'],text,source_status,
                 r.get('titulo',''),r.get('publicador',''),alert,notes.get(pid,''),
                 'Identidad, hablante y autenticidad: pendientes. No se asignó aprobación.']
        cards.append('<section><h2>'+html.escape(content[0])+'</h2>'+''.join('<p>'+html.escape(t)+'</p>' for t in content[1:] if t)+
                     '<p><a href="'+html.escape(r['fuente'])+'" target="_blank" rel="noreferrer">Fuente</a> · '+
                     '<a href="revisar_referencias.html#ficha-'+pid+'">Ficha y medios locales</a></p></section>')
    n=sum(r['consulta_completada'] for r in results);technical=sum(q['apta_tecnicamente'] for q in quality.values())
    page='<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Estado de referencias</title><style>body{font:16px/1.6 Arial;max-width:1000px;margin:30px auto;padding:20px;color:#193247}section{padding:18px;border:1px solid #ccd4dc;border-radius:8px;margin:16px 0}h2{font-size:20px}</style><h1>Estado de las 75 referencias</h1><p>Consultas de procedencia completadas: '+str(n)+'/75. Referencias con lectura y audio técnicamente adecuados: '+str(technical)+'/75.</p><p>Este informe separa calidad de archivos, metadatos de procedencia y decisiones pendientes. No es una certificación de identidad o autenticidad. La publicación en YouTube tampoco acredita permiso de reutilización.</p>'+''.join(cards)+'</html>'
    (DEST/'estado_referencias.html').write_text(page,encoding='utf-8')
    print(f'Fuentes consultadas: {n}/75. Calidad técnica: {technical}/75. Sin aprobaciones asignadas.')


if __name__=='__main__':
    main()
