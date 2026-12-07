"""Panel de revisión individual de todos los clips; no asigna aprobaciones."""
import html
import json
from pathlib import Path

from archivos import read

ROOT=Path(__file__).resolve().parent
PREP=ROOT/'data/preparacion_75'


def build():
    inventory={r['clip_id']:r for r in read(PREP/'auditoria_etiquetas/inventario_clips.csv')}
    people={r['persona_id']:r for r in read(ROOT/'personas.csv')}
    metadata={r['video_id']:r for r in read(ROOT/'data/base_v3/metadatos.csv')+read(ROOT/'data/metadatos.csv')}
    clips=[]
    for row in read(PREP/'manifiesto_provisional.csv'):
        pid=row['persona_id_candidata'];record=inventory[row['clip_id']]
        path=(ROOT/row['archivo']).resolve()
        if not path.is_relative_to(PREP.resolve()):raise ValueError('Ruta de clip no permitida')
        source=metadata.get(row['video_id'],{})
        clips.append(dict(row,nombre=people[pid]['nombre'],video=path.relative_to(PREP).as_posix(),
            version_video=record['version_video'],tecnico=record['control_tecnico_vigente']=='True',
            titulo=source.get('titulo','Sin título registrado'),canal=source.get('canal','Sin canal registrado'),
            fuente=record['url_fuente']))
    options=''.join('<option value="'+html.escape(pid)+'">'+html.escape(pid+' — '+p['nombre'])+'</option>' for pid,p in people.items())
    payload=json.dumps(clips,ensure_ascii=False).replace('<','\\u003c')
    js=(ROOT/'panel_clips_completo.js').read_text(encoding='utf-8')
    page='''<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Revisión individual de clips — Grupo 7</title><style>
body{font:16px/1.5 Arial,sans-serif;background:#f3f5f7;color:#172b3c;max-width:1180px;margin:auto;padding:22px}h1{font-size:26px}button,input,select,textarea{font:inherit;padding:8px}button{cursor:pointer}header,.card{background:white;padding:18px;border:1px solid #ccd6df;border-radius:8px;margin-bottom:16px}.grid{display:grid;grid-template-columns:1.4fr 1fr;gap:20px}video{width:100%;max-height:430px;background:#111}.photos{display:flex;gap:6px}.photos img{width:30%;object-fit:contain}label{display:block;margin:9px 0}textarea{box-sizing:border-box;width:100%;min-height:65px}#mensaje{color:#8a300b}a{color:#1259a1}#id{overflow-wrap:anywhere}.tools{display:flex;gap:8px;flex-wrap:wrap}audio{max-width:100%}@media(max-width:800px){.grid{grid-template-columns:1fr}}
</style><header><h1>Revisión de todos los clips candidatos</h1>
<p>Revisa cada clip y su procedencia antes de etiquetarlo. El nombre es candidato; las imágenes y los títulos no confirman quién aparece o habla. Una entrevista descargada no se considera auténtica automáticamente.</p>
<div class="tools"><select id="persona"><option value="">Todas las personas</option>OPTIONS</select>
<select id="filtro"><option value="todos">Todos los estados</option><option value="pendiente">Pendientes</option><option value="aceptado">Aceptados</option><option value="rechazado">Rechazados</option><option value="tecnicos">Con alertas técnicas</option></select>
<button id="anterior">Anterior</button><button id="siguiente">Siguiente</button></div>
<p id="avance"></p><p id="mensaje" role="status"></p>
<div class="tools"><button id="csv">Exportar CSV de revisión</button><button id="backup">Guardar copia JSON</button><label>Recuperar JSON <input id="importar" type="file" accept=".json"></label></div>
<small>Los cambios se guardan en este navegador cuando es posible. Exporta el CSV y la copia JSON antes de cerrar. No hay aceptación por lotes.</small></header>
<div class="card" id="ficha"><h2 id="id"></h2><p id="detalle"></p><div class="grid"><div>
<video id="clip" controls preload="metadata"></video><p><a id="fuente" target="_blank" rel="noreferrer">Abrir la grabación fuente en este intervalo</a></p><p id="procedencia"></p>
<label>Estado <select id="estado"><option value="pendiente">Pendiente</option><option value="aceptado">Aceptado como base</option><option value="rechazado">Rechazado</option></select></label>
<label>Etiqueta <select id="etiqueta"><option value="">Sin etiqueta</option><option value="real">Base sin manipulación conocida, revisada</option></select></label>
<label><input id="clip_revisado" type="checkbox"> Vi y escuché este clip completo.</label>
<label><input id="rostro_coincide" type="checkbox"> Comprobé la persona candidata usando una fuente identificada.</label>
<label><input id="hablante_coincide" type="checkbox"> Comprobé quién habla; no es voz superpuesta ni de otro participante.</label>
<label><input id="fuente_comprobada" type="checkbox"> Revisé la grabación fuente y su procedencia.</label>
<label><input id="autenticidad_comprobada" type="checkbox"> Revisé la autenticidad de la base y no encontré una alteración conocida.</label>
<label>Evidencia de procedencia y autenticidad (enlace, momento y comprobación realizada)<textarea id="evidencia_autenticidad"></textarea></label>
<label><input id="sincronia_labial_verificada" type="checkbox"> Revisé la sincronía labial de este clip.</label>
<label>Resultado de esa revisión <select id="sincronia_labial"><option value="no_verificada">No verificada</option><option value="sincronizado">Sincronizado</option><option value="desincronizado">Desincronizado</option><option value="no_evaluable">No evaluable</option></select></label>
<label>Observación o motivo de rechazo<textarea id="observacion"></textarea></label>
</div><aside><h3>Referencias candidatas</h3><div id="fotos" class="photos"></div><p>Voz de referencia:</p><audio id="voz" controls preload="none"></audio><p><a id="referencias">Abrir ficha de referencias y alertas</a></p><p>Compara el clip con la fuente y con las referencias. Que se parezcan no demuestra autenticidad. Si hay duda, conserva el estado pendiente o rechaza la muestra.</p></aside></div></div>
<script id="datos" type="application/json">PAYLOAD</script><script>SCRIPT</script></html>'''
    page=page.replace('SCRIPT',js).replace('OPTIONS',options).replace('PAYLOAD',payload)
    output=PREP/'revision_completa_clips.html';output.write_text(page,encoding='utf-8')
    print(output,'—',len(clips),'clips, sin aprobaciones asignadas')


if __name__=='__main__':build()
