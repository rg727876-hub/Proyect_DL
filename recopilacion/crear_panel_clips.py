"""Muestra clips provisionales por persona, sin aprobar etiquetas ni identidades."""
import html,json
from collections import defaultdict
from pathlib import Path
from archivos import read

ROOT=Path(__file__).resolve().parent;DEST=ROOT/'data/preparacion_75'

if __name__=='__main__':
    rows=read(DEST/'manifiesto_provisional.csv');coverage=read(DEST/'cobertura_por_persona.csv')
    qc_path=DEST/'validacion_medios.jsonl'
    qc={row['clip_id']:row for row in (json.loads(line) for line in qc_path.read_text(encoding='utf-8').splitlines())} if qc_path.exists() else {}
    grouped=defaultdict(list)
    for row in rows:grouped[row['persona_id_candidata']].append(row)
    cards=[]
    for person in coverage:
        pid=person['persona_id'];samples=grouped[pid];by_video=defaultdict(list)
        for row in samples:by_video[row['video_id']].append(row)
        selected=[]
        for video in sorted(by_video):
            group=by_video[video];warned=[r for r in group if qc.get(r['clip_id'],{}).get('encuadre_revisar')]
            selected.append(warned[0] if warned else group[len(group)//2])
            if len(selected)==4:break
        media=[]
        for row in selected:
            target=(ROOT/row['archivo']).resolve()
            if not target.is_relative_to(DEST.resolve()):raise ValueError('Clip fuera de la preparación provisional')
            rel=target.relative_to(DEST).as_posix();start=int(float(row['inicio_s']))
            warning='<p class="missing">Revisar encuadre después de exportar.</p>' if qc.get(row['clip_id'],{}).get('encuadre_revisar') else ''
            media.append('<div><video controls preload="none" src="'+html.escape(rel)+'"></video><p>'+html.escape(row['clip_id'])+'</p>'+warning+'<p><a target="_blank" rel="noreferrer" href="https://www.youtube.com/watch?v='+html.escape(row['video_id'])+'&amp;t='+str(start)+'s">Abrir fuente en el momento del clip</a></p></div>')
        content=''.join(media) if media else '<p class="missing">Sin muestras técnicas suficientes. Hace falta revisar o sustituir fuentes.</p>'
        cards.append('<section id="'+pid+'" data-name="'+html.escape((pid+' '+person['nombre']).lower())+'" data-empty="'+('1' if not samples else '0')+'"><h2>'+pid+' — '+html.escape(person['nombre'])+'</h2><p>Partición propuesta: '+html.escape(person['split_propuesto'])+' · Heredados: '+person['clips_heredados']+' · Nuevos provisionales: '+person['clips_nuevos_provisionales']+'</p><p><a href="../revision_referencias/revisar_referencias.html#ficha-'+pid+'">Ver la ficha de referencias y sus alertas</a></p><div class="grid">'+content+'</div></section>')
    css='body{font:16px Arial;color:#192938;background:#f3f5f7;max-width:1150px;margin:auto;padding:24px}header{position:sticky;top:0;background:#f3f5f7;padding:12px;z-index:2}section{background:white;border:1px solid #d3dbe3;border-radius:8px;margin:20px 0;padding:20px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}video{width:100%;max-height:320px;background:#111}p{line-height:1.5;overflow-wrap:anywhere}input,select{padding:10px}.missing{color:#8b2d1c}section[hidden]{display:none}'
    js="""const fold=s=>s.toLowerCase().normalize('NFD').replace(/[\\u0300-\\u036f]/g,'');function apply(){const value=fold(document.getElementById('search').value);const only=document.getElementById('empty').checked;document.querySelectorAll('section').forEach(s=>s.hidden=!fold(s.dataset.name).includes(value)||(only&&s.dataset.empty!=='1'));}document.getElementById('search').addEventListener('input',apply);document.getElementById('empty').addEventListener('change',apply);"""
    page='<!doctype html><html lang="es"><meta charset="utf-8"><title>Clips provisionales — Grupo 7</title><style>'+css+'</style><header><h1>Clips provisionales de 75 personas</h1><input id="search" placeholder="Buscar nombre o ID"><label><input type="checkbox" id="empty"> Solo personas sin clips</label></header><p><strong>Material pendiente de validación. No está listo para entrenar.</strong> El nombre es la etiqueta candidata del inventario, no una identidad confirmada. Se muestran hasta cuatro ejemplos por persona; esta muestra no valida el resto de los clips. El filtrado técnico no determina autenticidad, quién habla ni sincronización de labios.</p>'+''.join(cards)+'<script>'+js+'</script></html>'
    page=page.replace('<p><strong>Material pendiente', '<p><a href="revision_completa_clips.html">Abrir revisión individual de todos los clips y exportar decisiones</a></p><p><strong>Material pendiente')
    output=DEST/'revisar_clips_provisionales.html';output.write_text(page,encoding='utf-8');print(output)
