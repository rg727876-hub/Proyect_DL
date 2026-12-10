const key = 'revision-g7-referencias-v2';
const sections = [...document.querySelectorAll('section[data-id]')];
const message = document.getElementById('mensaje');
let previous = {};
try { previous = JSON.parse(localStorage.getItem(key) || localStorage.getItem('revision-g7-referencias-v1') || '{}'); }
catch { message.textContent = 'Este navegador no guarda cambios locales. Exporta tu revisión antes de cerrar.'; }
if (!previous || Array.isArray(previous) || typeof previous !== 'object') previous = {};

function values() {
  return Object.fromEntries(sections.map(s => [s.dataset.id, {
    version: s.dataset.version,
    estado: s.querySelector('select').value,
    nota: s.querySelector('input[type=text]').value,
    rostro: s.querySelector('[name=rostro]').checked,
    voz: s.querySelector('[name=voz]').checked,
    fuentes: s.querySelector('[name=fuentes]').checked
  }]));
}
function restore(data) {
  sections.forEach(s => {
    const v = data[s.dataset.id];
    if (!v) return;
    if (v.version && v.version !== s.dataset.version) {
      s.querySelector('select').value='Pendiente';
      ['rostro','voz','fuentes'].forEach(name=>s.querySelector(`[name=${name}]`).checked=false);
      s.querySelector('input[type=text]').value=String(v.nota||'')+'\n[Los archivos cambiaron. Revisión anterior: '+String(v.estado||'Pendiente')+'. Requiere revisar la referencia actualizada.]';
      return;
    }
    s.querySelector('input[type=text]').value = String(v.nota || '');
    ['rostro','voz','fuentes'].forEach(name => s.querySelector(`[name=${name}]`).checked = v[name] === true);
    const validStates = [...s.querySelector('select').options].map(o => o.value);
    s.querySelector('select').value = validStates.includes(v.estado) ? v.estado : 'Pendiente';
    if (s.querySelector('select').value.startsWith('Referencia aceptada') && (!(v.rostro && v.voz && v.fuentes) || !v.version || s.dataset.tecnica !== '1')) {
      s.querySelector('select').value = 'Pendiente';
      s.querySelector('input[type=text]').value += '\n[Registro anterior: '+v.estado+'. Requiere tres comprobaciones y calidad técnica vigente.]';
    }
  });
}
function persist() {
  try { localStorage.setItem(key, JSON.stringify(values())); }
  catch { message.textContent = 'No se pudo guardar en el navegador. Usa Guardar copia de revisión.'; }
  const accepted = sections.filter(s => s.querySelector('select').value.startsWith('Referencia aceptada')).length;
  document.getElementById('avance').textContent = `${accepted} de ${sections.length} referencias aceptadas por el revisor`;
}
function download(name, contents, type) {
  const url = URL.createObjectURL(new Blob([contents], {type}));
  const a = document.createElement('a'); a.href=url; a.download=name; a.click();
  setTimeout(() => URL.revokeObjectURL(url),1000);
}
restore(previous);
sections.forEach(s => {
  s.addEventListener('change', () => {
    const checks = [...s.querySelectorAll('input[type=checkbox]')];
    if (s.querySelector('select').value.startsWith('Referencia aceptada') && (!checks.every(c => c.checked) || s.dataset.tecnica !== '1')) {
      s.querySelector('select').value = 'Pendiente';
      message.textContent = 'Antes de aceptar, confirma rostro, voz y separación de fuentes; la referencia también debe pasar la auditoría de calidad actual.';
    } else message.textContent = '';
    persist(); filter();
  });
  s.querySelector('input[type=text]').addEventListener('input',persist);
});
document.getElementById('export').onclick = () => {
  persist();
  const quote = s => '"'+String(s).replaceAll('"','""')+'"';
  const rows = ['persona_id;version_archivos;estado_revision;rostro_comprobado;voz_comprobada;fuentes_independientes;observacion',
    ...Object.entries(values()).map(([id,v]) => [id,v.version,v.estado,v.rostro,v.voz,v.fuentes,v.nota].map(quote).join(';'))];
  download('revision_humana_referencias.csv','\ufeff'+rows.join('\r\n'),'text/csv;charset=utf-8');
};
document.getElementById('backup').onclick = () => download('revision_referencias.json', JSON.stringify(values(),null,2),'application/json');
document.getElementById('importar').onchange = async e => {
  try {
    const file=e.target.files[0]; if(!file)return;
    const data=JSON.parse(await file.text());
    if(!data || Array.isArray(data) || typeof data !== 'object')throw Error('Formato inválido');
    restore(data); persist(); filter(); message.textContent='Revisión recuperada.';
  } catch { message.textContent='No se pudo abrir la copia JSON de revisión.'; }
};
function filter() {
  const fold=s=>s.toLocaleLowerCase('es').normalize('NFD').replace(/[\u0300-\u036f]/g,'');
  const search=fold(document.getElementById('buscar').value);
  const mode=document.getElementById('filtro').value;
  sections.forEach(s => {
    const match=fold(s.querySelector('h2').textContent).includes(search);
    const state=s.querySelector('select').value;
    s.hidden = !match || (mode==='alertas' && s.dataset.alertas!=='1') ||
      (mode==='incompletas' && s.dataset.completa==='1') || (mode==='pendientes' && state!=='Pendiente');
  });
}
document.getElementById('buscar').addEventListener('input',filter);
document.getElementById('filtro').addEventListener('change',filter);
document.querySelectorAll('a[href^="#ficha-"]').forEach(a=>a.addEventListener('click',()=>{
  document.getElementById('buscar').value='';document.getElementById('filtro').value='todas';filter();
}));
persist(); filter();
