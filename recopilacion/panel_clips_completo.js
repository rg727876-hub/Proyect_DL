'use strict';
const CAMPOS_CLIP = ['clip_id','version_video','persona_id_candidata','estado_revision','etiqueta','clip_revisado','rostro_coincide','hablante_coincide','fuente_comprobada','autenticidad_comprobada','evidencia_autenticidad','sincronia_labial_verificada','sincronia_labial','observacion'];
const COMPROBACIONES_CLIP = ['clip_revisado','rostro_coincide','hablante_coincide','fuente_comprobada','autenticidad_comprobada'];
function decisionClip(clip, value = {}) {
  if (!value || Array.isArray(value) || typeof value !== 'object') value = {};
  const vigente = value.version_video === clip.version_video && value.persona_id_candidata === clip.persona_id_candidata;
  const state = vigente && ['pendiente','aceptado','rechazado'].includes(value.estado_revision) ? value.estado_revision : 'pendiente';
  const result = {clip_id:clip.clip_id,version_video:clip.version_video,persona_id_candidata:clip.persona_id_candidata,estado_revision:state,etiqueta:vigente && value.etiqueta === 'real' ? 'real' : '',evidencia_autenticidad:vigente ? String(value.evidencia_autenticidad || '') : '',observacion:String(value.observacion || '')};
  for (const key of [...COMPROBACIONES_CLIP,'sincronia_labial_verificada']) result[key] = vigente && value[key] === true;
  result.sincronia_labial = result.sincronia_labial_verificada && ['sincronizado','desincronizado','no_evaluable'].includes(value.sincronia_labial) ? value.sincronia_labial : 'no_verificada';
  if (result.sincronia_labial === 'no_verificada') result.sincronia_labial_verificada = false;
  if (result.estado_revision === 'aceptado' && (!clip.tecnico || result.etiqueta !== 'real' || !COMPROBACIONES_CLIP.every(key => result[key]) || !result.evidencia_autenticidad.trim())) result.estado_revision = 'pendiente';
  if (!vigente && value.version_video) result.observacion += '\n[El archivo o la persona candidata cambió; repetir la revisión.]';
  return result;
}
function csvClips(rows) {
  const quote = value => '"' + String(value ?? '').replace(/"/g,'""') + '"';
  return '\ufeff' + [CAMPOS_CLIP,...rows.map(row => CAMPOS_CLIP.map(key => row[key]))].map(row => row.map(quote).join(';')).join('\r\n');
}
if (typeof module !== 'undefined') module.exports = {decisionClip,csvClips,CAMPOS_CLIP,COMPROBACIONES_CLIP};
if (typeof document !== 'undefined') {
  const clips = JSON.parse(document.getElementById('datos').textContent);
  const el = id => document.getElementById(id), key = 'g7-revision-clips-v1';
  let decisions = {}, visible = clips, index = 0;
  try { const saved=JSON.parse(localStorage.getItem(key) || '{}'); if(saved && !Array.isArray(saved) && typeof saved==='object') decisions=saved; } catch { el('mensaje').textContent='Exporta tu revisión: no se pudo recuperar almacenamiento local.'; }
  for (const clip of clips) decisions[clip.clip_id]=decisionClip(clip,decisions[clip.clip_id]);
  function persist() {
    try { localStorage.setItem(key,JSON.stringify(decisions)); } catch { el('mensaje').textContent='No se pudo guardar localmente. Exporta CSV y JSON antes de cerrar.'; }
    counts();
  }
  function counts() {
    const accepted=clips.filter(c=>decisions[c.clip_id].estado_revision==='aceptado').length;
    const rejected=clips.filter(c=>decisions[c.clip_id].estado_revision==='rechazado').length;
    el('avance').textContent=`${accepted} aceptados · ${rejected} rechazados · ${clips.length-accepted-rejected} pendientes · ${visible.length} en el filtro`;
  }
  function render() {
    const clip=visible[index];el('ficha').hidden=!clip;counts();if(!clip)return;
    const d=decisions[clip.clip_id];el('id').textContent=clip.clip_id+' — '+clip.nombre;
    el('detalle').textContent=`${index+1} de ${visible.length} · ${clip.split_propuesto} · ${clip.inicio_s}–${clip.fin_s} s · Etiqueta heredada: ${clip.etiqueta_original || 'ninguna'} (no aprobada de nuevo) · Control técnico: ${clip.tecnico ? 'superado' : 'con alertas o pendiente de corrección'}`;
    el('clip').pause();el('clip').src=clip.video;
    el('fuente').href=clip.fuente;el('procedencia').textContent=clip.titulo+' · '+clip.canal;
    el('estado').value=d.estado_revision;el('etiqueta').value=d.etiqueta;
    for(const field of [...COMPROBACIONES_CLIP,'sincronia_labial_verificada']) el(field).checked=d[field];
    for(const field of ['evidencia_autenticidad','sincronia_labial','observacion']) el(field).value=d[field];
    el('fotos').replaceChildren();
    for(let n=1;n<=3;n++){const img=document.createElement('img');img.src=`../referencias/${clip.persona_id_candidata}/ref_${n}.jpg`;img.alt='Referencia candidata '+n;el('fotos').append(img);}
    el('voz').pause();el('voz').src=`../referencias/${clip.persona_id_candidata}/voz.wav`;
    el('referencias').href=`../revision_referencias/revisar_referencias.html#ficha-${clip.persona_id_candidata}`;
  }
  function save() {
    const clip=visible[index];if(!clip)return;
    const d={...decisions[clip.clip_id],estado_revision:el('estado').value,etiqueta:el('etiqueta').value};
    for(const field of [...COMPROBACIONES_CLIP,'sincronia_labial_verificada']) d[field]=el(field).checked;
    for(const field of ['evidencia_autenticidad','sincronia_labial','observacion']) d[field]=el(field).value;
    decisions[clip.clip_id]=decisionClip(clip,d);
    if(d.estado_revision==='aceptado' && decisions[clip.clip_id].estado_revision!=='aceptado')el('mensaje').textContent='Para aceptar faltan comprobaciones, evidencia o control técnico. La muestra sigue pendiente.';
    else el('mensaje').textContent='Decisión individual guardada. Exporta para usarla en el proyecto.';
    el('estado').value=decisions[clip.clip_id].estado_revision;persist();
  }
  function filter(){visible=clips.filter(c=>(!el('persona').value || c.persona_id_candidata===el('persona').value) && (el('filtro').value==='todos' || (el('filtro').value==='tecnicos' ? !c.tecnico : decisions[c.clip_id].estado_revision===el('filtro').value)));index=0;render();}
  for(const field of ['estado','etiqueta',...COMPROBACIONES_CLIP,'sincronia_labial_verificada','sincronia_labial','evidencia_autenticidad','observacion'])el(field).addEventListener('change',save);
  el('persona').onchange=filter;el('filtro').onchange=filter;
  el('anterior').onclick=()=>{save();index=Math.max(0,index-1);render();};
  el('siguiente').onclick=()=>{save();index=Math.min(visible.length-1,index+1);render();};
  function download(name,text,type){const url=URL.createObjectURL(new Blob([text],{type}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  el('csv').onclick=()=>{save();download('revision_clips.csv',csvClips(clips.map(c=>decisions[c.clip_id])),'text/csv;charset=utf-8');};
  el('backup').onclick=()=>{save();download('revision_clips.json',JSON.stringify({tipo:'g7-revision-clips',registros:decisions},null,2),'application/json');};
  el('importar').onchange=async event=>{
    try {
      const file=event.target.files[0];if(!file)return;
      const data=JSON.parse(await file.text());if(data.tipo!=='g7-revision-clips' || !data.registros || Array.isArray(data.registros) || typeof data.registros!=='object')throw Error('Formato inválido');
      const incoming={};for(const c of clips)incoming[c.clip_id]=decisionClip(c,data.registros[c.clip_id]);
      if(!window.confirm('La copia sustituirá las decisiones locales. Guarda antes un respaldo si lo necesitas.'))return;
      decisions=incoming;persist();filter();el('mensaje').textContent='Copia recuperada; los archivos con versión distinta quedan pendientes.';
    } catch { el('mensaje').textContent='No se pudo recuperar la copia JSON.'; }
  };
  render();
}
