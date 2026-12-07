"""Integra controles técnicos completos sin asignar etiquetas de autenticidad."""
import json
from collections import Counter
from pathlib import Path
from archivos import read
from ventanas_candidatas import write_csv

ROOT=Path(__file__).resolve().parent;PREP=ROOT/'data/preparacion_75'


def records(path):
    return {r['clip_id']:r for r in (json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip())}


def main():
    rows=read(PREP/'manifiesto_provisional.csv')
    inherited=records(PREP/'revision_encuadres_heredados.jsonl')
    ids={r['clip_id'] for r in rows if r['procedencia']=='dataset_v3_heredado'}
    if set(inherited)!=ids:raise ValueError('La revisión de encuadres heredados no está completa')
    checked=records(PREP/'validacion_medios.jsonl');result=[];excluded=[];valid_counts=Counter()
    for row in rows:
        path=ROOT/row['archivo'];stat=path.stat();record=checked.get(row['clip_id'])
        if not record or record.get('bytes')!=stat.st_size or record.get('mtime_ns')!=stat.st_mtime_ns:
            raise ValueError('Falta comprobar el archivo actual: '+row['clip_id'])
        if row['clip_id'] in inherited:
            framing=inherited[row['clip_id']]
            if framing['bytes']!=stat.st_size or framing['mtime_ns']!=stat.st_mtime_ns:
                raise ValueError('Cambió el clip después de revisar el encuadre: '+row['clip_id'])
            record.update(framing)
        result.append(record)
        if not record.get('lectura_ok') or record.get('encuadre_revisar'):
            excluded.append(dict(clip_id=row['clip_id'],persona_id_candidata=row['persona_id_candidata'],
                archivo=row['archivo'],motivo='lectura_incorrecta' if not record.get('lectura_ok') else 'encuadre_ambiguo_o_ausente',
                rostros_por_imagen=json.dumps(record.get('rostros_por_imagen',[])),accion='no_exportar_sin_corregir',etiqueta_autenticidad='pendiente'))
        else:valid_counts[row['persona_id_candidata']]+=1
    temp=PREP/'validacion_medios.jsonl.tmp'
    temp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result),encoding='utf-8');temp.replace(PREP/'validacion_medios.jsonl')
    summary=dict(clips_comprobados=len(result),lectura_correcta=sum(r['lectura_ok'] for r in result),
        archivos_con_fallo=[r['clip_id'] for r in result if not r.get('lectura_ok')],
        clips_con_encuadre_para_revisar=[r['clip_id'] for r in result if r.get('encuadre_revisar')],
        clips_nuevos_con_encuadre_para_revisar=[r['clip_id'] for r in result if r.get('encuadre_revisar') and r.get('procedencia')=='recopilacion_provisional'],
        encuadres_heredados_comprobados=len(inherited),limite='Control técnico de todos los clips; no confirma identidad, hablante, sincronía ni autenticidad.')
    (PREP/'validacion_medios_resumen.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    write_csv(PREP/'exclusiones_tecnicas.csv',excluded,['clip_id','persona_id_candidata','archivo','motivo','rostros_por_imagen','accion','etiqueta_autenticidad'])
    coverage=read(PREP/'cobertura_por_persona.csv')
    for person in coverage:
        person['tecnicamente_validos']=valid_counts[person['persona_id']]
        person['con_alertas_tecnicas']=int(person['total_provisional'])-valid_counts[person['persona_id']]
    write_csv(PREP/'cobertura_por_persona.csv',coverage)
    print('Total:',len(result),'Técnicamente utilizables:',sum(valid_counts.values()),'Excluidos técnicos:',len(excluded),flush=True)


if __name__=='__main__':main()
