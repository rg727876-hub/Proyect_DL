"""Panel local para revisar fotos y escuchar voces sin aprobar identidades automáticamente."""
import csv,html,json,hashlib
from archivos import read
from calidad_referencias import comprobar_registro
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
DEST=DATA/"revision_referencias"
if __name__=="__main__":
    items=json.loads((DEST/"resumen.json").read_text(encoding="utf-8"))
    media={r['video_id']:r for r in read(DATA/'base_v3/metadatos.csv')+read(DATA/'metadatos.csv')+read(DEST/'metadatos_contrastados.csv')}
    source_notes_path=DEST/'observaciones_fuente.json'
    source_notes=json.loads(source_notes_path.read_text(encoding='utf-8')) if source_notes_path.exists() else {}
    cards=[]
    quality_path=DEST/'calidad_referencias.json'
    quality={r['persona_id']:r for r in json.loads(quality_path.read_text(encoding='utf-8'))['referencias']} if quality_path.exists() else {}
    for row in items:
        pid=row["persona_id"]
        digest=hashlib.sha256()
        for item in sorted((DATA/'referencias'/pid).glob('*')):
            if item.is_file() and item.suffix.lower() in ['.jpg','.wav']:
                digest.update(item.name.encode());digest.update(item.read_bytes())
        version=digest.hexdigest()
        quality_error=comprobar_registro(quality.get(pid),version)
        photos="".join('<a target="_blank" href="../referencias/'+pid+'/'+p.name+'"><img loading="lazy" src="../referencias/'+pid+'/'+p.name+'" alt="Foto de referencia"></a>' for p in sorted((DATA/"referencias"/pid).glob("ref_*.jpg")))
        voice=('<audio controls preload="none" src="../referencias/'+pid+'/voz.wav"></audio>') if (DATA/"referencias"/pid/"voz.wav").exists() else '<p>Falta grabación de referencia.</p>'
        voice+='<p><strong>Calidad de archivos:</strong> '+html.escape(quality_error or 'Lectura y audio pasan el control técnico vigente; identidad y hablante pendientes.')+'</p>'
        vid=row.get("video_fuente","")
        if pid in source_notes:
            voice+='<p><strong>Revisión de la fuente:</strong> '+html.escape(source_notes[pid])+'</p>'
        notas=html.escape(row.get('notas_extraccion',''))
        voice += '<details><summary>Historial de extracción (puede incluir alertas anteriores)</summary><p>'+notas+'</p></details>' if notas else ''
        if row.get('marca_historica_sin_causa_actual'):
            voice += '<p>La marca anterior no tiene causa técnica vigente en esta auditoría. La identidad y el hablante siguen pendientes de confirmación humana.</p>'
        if row.get('fuente_adicional_contraste'):
            voice += '<p><a target="_blank" rel="noreferrer" href="'+html.escape(row['fuente_adicional_contraste'])+'">Abrir fuente adicional de contraste (referencia sin aprobar)</a></p>'
        similar=row.get('referencias_similares_actuales','')
        if similar:
            import re
            targets=re.findall(r'p\d{3}',similar)
            voice += '<p>Comparar archivos: '+', '.join('<a href="#ficha-'+target+'">'+target+'</a>' for target in targets)+'. La similitud numérica no confirma identidad.</p>'
        sources=[]
        for source_row in media.values():
            if source_row['persona_id']!=pid:continue
            label=' — referencia propuesta' if source_row['video_id']==vid else ' — consulta candidata'
            sources.append('<li><a target="_blank" rel="noreferrer" href="https://www.youtube.com/watch?v='+html.escape(source_row['video_id'])+'">'+html.escape(source_row.get('titulo',''))+'</a> — '+html.escape(source_row.get('canal',''))+label+'</li>')
        voice += '<details><summary>Comparar grabaciones y revisar independencia ('+str(len(sources))+')</summary><ul>'+''.join(sources)+'</ul></details>'
        timestamp=int(float(row.get("voz_desde_segundos") or 0))
        contexto=('<p>Contexto de la referencia propuesta:</p><video controls preload="none" width="640" src="'+pid+'_contexto.mp4"></video>') if (DEST/(pid+'_contexto.mp4')).exists() else ''
        source=('<a target="_blank" rel="noreferrer" href="https://www.youtube.com/watch?v='+html.escape(vid)+'&t='+str(timestamp)+'s">Abrir grabación fuente en el momento de la voz</a>') if vid else ''
        cards.append('<section id="ficha-'+pid+'" data-id="'+pid+'" data-version="'+version+'" data-alertas="'+('1' if row['observaciones'] else '0')+'" data-completa="'+('1' if row['estado']!='referencia_incompleta' else '0')+'"><h2>'+pid+' — '+html.escape(row['nombre'])+'</h2><p>'+html.escape(row['observaciones'] or 'Sin alertas técnicas. Esto no confirma identidad o autenticidad.')+'</p><div class="photos">'+photos+'</div>'+voice+contexto+'<p>'+source+'</p><label>Resultado de revisión humana <select><option>Pendiente</option><option>Referencia aceptada tras revisión</option><option>Rechazada: rostro incorrecto o dudoso</option><option>Rechazada: voz incorrecta o dudosa</option><option>Rechazada: calidad insuficiente</option></select></label><fieldset><legend>Comprobaciones del revisor</legend><label><input type="checkbox" name="rostro"> Contrasté el rostro con la fuente</label><br><label><input type="checkbox" name="voz"> Escuché y comprobé quién habla</label><br><label><input type="checkbox" name="fuentes"> Referencia y consultas proceden de grabaciones independientes</label></fieldset><p><label>Observación <input type="text" placeholder="Qué comprobaste y qué debe corregirse"></label></p></section>')
        cards[-1]=cards[-1].replace('<section ', '<section data-tecnica="'+('0' if quality_error else '1')+'" ',1)
    css='body{font:16px Arial;background:#f4f6f8;color:#182331;max-width:1100px;margin:30px auto;padding:20px}section{background:white;border:1px solid #ccd4dc;border-radius:8px;margin:20px 0;padding:20px}.photos{display:flex;gap:10px;flex-wrap:wrap}.photos img{width:260px;height:200px;object-fit:contain;background:#eef1f4}audio{margin-top:15px;width:90%}input[type=text]{width:85%;padding:8px}fieldset{margin-top:15px}video{max-width:100%}section[hidden]{display:none}select,button{padding:9px}header{position:sticky;top:0;background:#f4f6f8;padding:10px;border-bottom:1px solid #ddd}'
    js=(ROOT/'panel_referencias.js').read_text(encoding='utf-8')
    page='<!doctype html><html lang="es"><meta charset="utf-8"><title>Revisión de referencias del Grupo 7</title><style>'+css+'</style><header><h1>Referencias personales</h1><button id="export">Guardar revisión en CSV</button> <button id="backup">Guardar copia de revisión</button> <label>Recuperar revisión <input type="file" id="importar" accept=".json"></label><p id="avance"></p><p id="mensaje" role="status"></p><input id="buscar" placeholder="Buscar nombre o ID"><select id="filtro"><option value="todas">Todas</option><option value="alertas">Con alertas</option><option value="incompletas">Incompletas</option><option value="pendientes">Pendientes</option></select></header><p>Revisa las fotos, escucha la voz y contrasta con la grabación fuente. Las alertas son controles técnicos; no confirman quién aparece o habla. La ausencia de alerta no acredita autenticidad. Antes de aceptar, comprueba también que la fuente sea independiente de las consultas.</p><p>Las selecciones quedan guardadas en este navegador. Exporta el CSV para conservarlas junto al proyecto.</p>'+''.join(cards)+'<script>'+js+'</script></html>'
    path=DEST/'revisar_referencias.html';path.write_text(page,encoding='utf-8');print(path)
