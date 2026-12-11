'use strict';
let token = '', ultimo = null;
const $ = id => document.getElementById(id);
function mensaje(text, error=false){$('estado').textContent=text;$('estado').className=error?'estado error':'estado';}
async function api(path, options={}){
  options.headers={...(options.headers||{}),...(token?{'Authorization':'Bearer '+token}:{})};
  const response=await fetch(path,{...options,signal:AbortSignal.timeout(120000)});
  const data=await response.json();
  if(!response.ok){
    if(response.status===401){$('acceso').hidden=false;$('clave').focus();}
    throw new Error(typeof data.detail==='string'?data.detail:'Revisa los archivos y el segundo inicial.');
  }
  return data;
}
async function informacion(){
  try{const data=await api('/api/modelo');$('modelo').textContent=(data.nombre||'Piloto neuronal peruano')+(data.metricas?' · Macro-F1 de validación: '+data.metricas.macro_f1_intervenciones.toFixed(3)+' en '+data.metricas.muestras+' entradas.':'');$('bloque-ejemplos').hidden=data.ejemplos_disponibles===false;}
  catch(e){$('modelo').textContent='Información del modelo no disponible.';if(e.message)mensaje(e.message,true);}
}
function mostrar(data){
  ultimo=data;$('resultado').hidden=false;$('titulo-resultado').textContent=data.etiqueta;
  $('descripcion').textContent=data.descripcion;
  $('detalle').textContent=data.modelo+(data.segundos_proceso!==undefined?' · '+data.segundos_proceso+' s de procesamiento':'');
  $('ejemplo').hidden=!data.ejemplo_conocido_de_validacion;
  if(data.ejemplo_conocido_de_validacion)$('ejemplo').textContent='Intervención registrada en este ejemplo: '+data.clases[data.clase_intervencion_registrada]+'. Predicción '+(data.clase===data.clase_intervencion_registrada?'correcta':'incorrecta')+' para esta entrada conocida de validación.';
  const q=data.calidad_entrada;
  $('calidad').textContent=q?`${q.imagenes_con_rostro}/16 imágenes con rostro · ventana ${q.inicio}–${q.inicio+2} s · ${q.segundos_voz_utilizados} s de voz de referencia. Identidad y autenticidad sin verificar.`:'Ejemplo preparado previamente con el mismo formato de entradas del modelo.';
  $('probabilidades').replaceChildren();
  data.probabilidades.forEach((value,i)=>{
    const row=document.createElement('div');row.className='probabilidad';
    const header=document.createElement('div'),label=document.createElement('span'),number=document.createElement('strong');
    label.textContent=data.clases[i];number.textContent=(value*100).toFixed(1)+' %';header.append(label,number);
    const bar=document.createElement('progress');bar.max=1;bar.value=value;bar.setAttribute('aria-label',data.clases[i]);row.append(header,bar);$('probabilidades').append(row);
  });
  const base=data.comparacion_sin_referencias;
  $('comparacion').hidden=!base;
  if(base){
    $('titulo-base').textContent=base.etiqueta;$('descripcion-base').textContent=base.descripcion;
    $('probabilidades-base').replaceChildren();
    base.probabilidades.forEach((value,i)=>{
      const row=document.createElement('div');row.className='probabilidad';const header=document.createElement('div');
      const label=document.createElement('span'),number=document.createElement('strong');label.textContent=base.clases[i];number.textContent=(100*value).toFixed(1)+' %';header.append(label,number);
      const progress=document.createElement('progress');progress.max=1;progress.value=value;progress.setAttribute('aria-label',base.clases[i]+' sin referencias');row.append(header,progress);$('probabilidades-base').append(row);
    });
  }
  mensaje('Análisis terminado.');
  $('resultado').scrollIntoView({behavior:'smooth',block:'nearest'});
}
async function analizar(path,options){
  document.querySelectorAll('button').forEach(b=>b.disabled=true);$('resultado').hidden=true;
  mensaje('Revisando el fragmento…');
  try{mostrar(await api(path,options));}catch(e){mensaje(e.name==='TimeoutError'?'La solicitud tardó demasiado. Intenta un archivo más pequeño.':e.message,true);}
  finally{document.querySelectorAll('button').forEach(b=>b.disabled=false);}
}
$('formulario').addEventListener('submit',e=>{e.preventDefault();analizar('/api/analizar',{method:'POST',body:new FormData(e.currentTarget)});});
document.querySelectorAll('[data-demo]').forEach(b=>b.addEventListener('click',()=>analizar('/api/demo/'+b.dataset.demo,{method:'POST'})));
$('conectar').addEventListener('click',()=>{token=$('clave').value;$('clave').value='';$('acceso').hidden=true;informacion();});
$('descargar').addEventListener('click',()=>{if(!ultimo)return;const url=URL.createObjectURL(new Blob([JSON.stringify(ultimo,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='deepfake_peru_reporte.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
for(const [id,type,limit] of [['video','video',32],['foto','foto',5],['voz','voz',10]]){
  let previous;
  $(id).addEventListener('change',()=>{
    if(previous)URL.revokeObjectURL(previous);const file=$(id).files[0],view=$('vista-'+type);view.hidden=true;
    if(id==='video')$('video-vacio').hidden=false;
    if(!file)return;if(file.size>limit*1024*1024){mensaje(`El archivo supera el límite de ${limit} MB.`,true);$(id).value='';return;}
    previous=URL.createObjectURL(file);view.src=previous;view.hidden=false;
    if(id==='video')$('video-vacio').hidden=true;
  });
}
informacion();
