"""Revalida inventario, huellas y separación de fuentes. No aprueba identidades."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from archivos import read
from calidad_referencias import comprobar_registro
from verificar_preparacion_75 import reference_version

ROOT = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def auditar():
    rows = read(ROOT/'data/preparacion_75/manifiesto_provisional.csv')
    audits = {r['clip_id']: r for r in (json.loads(l) for l in (ROOT/'data/preparacion_75/validacion_medios.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())}
    qualities = {r['persona_id']: r for r in json.loads((ROOT/'data/revision_referencias/calidad_referencias.json').read_text(encoding='utf-8'))['referencias']}
    refs = read(ROOT/'data/videos_referencia.csv')
    ref_ids = {r['video_id'] for r in refs}
    people = read(ROOT/'personas.csv')
    hashes, ids, videos, people_splits = defaultdict(list), Counter(), defaultdict(set), defaultdict(set)
    problems, outdated, excluded = [], [], []
    for r in rows:
        cid, pid, split = r['clip_id'], r['persona_id_candidata'], r['split_propuesto']
        p = ROOT/r['archivo']; ids[cid] += 1; videos[r['video_id']].add(split); people_splits[pid].add(split)
        if not p.is_file(): problems.append({'clip_id': cid, 'motivo': 'falta archivo'}); continue
        hashes[sha(p)].append({'clip_id': cid, 'split': split})
        a = audits.get(cid, {})
        if p.stat().st_size != a.get('bytes') or p.stat().st_mtime_ns != a.get('mtime_ns'):
            outdated.append(cid)
        if not a.get('lectura_ok') or a.get('encuadre_revisar', True): excluded.append(cid)
    bad_refs = []
    for person in people:
        pid = person['persona_id']
        reason = comprobar_registro(qualities.get(pid), reference_version(pid))
        if reason: bad_refs.append({'persona_id': pid, 'motivo': reason})
    cross_duplicates = [v for v in hashes.values() if len({r['split'] for r in v}) > 1]
    source_leaks = sorted(vid for vid, splits in videos.items() if len(splits) > 1)
    pid_leaks = sorted(pid for pid, splits in people_splits.items() if len(splits) > 1)
    reference_leaks = sorted(ref_ids & set(videos))
    status = json.loads((ROOT/'data/preparacion_75/estado_para_entrenar.json').read_text(encoding='utf-8'))
    summary = dict(fecha_utc=datetime.now(timezone.utc).isoformat(), provisional=True,
        clips=len(rows), candidatos=len(people_splits), conteos_clips=dict(Counter(r['split_propuesto'] for r in rows)),
        conteos_candidatos=dict(Counter(next(iter(s)) for s in people_splits.values())),
        referencias_tecnicas_vigentes=len(people)-len(bad_refs), fallos_referencias=bad_refs,
        archivos_ausentes=problems, auditorias_desactualizadas=outdated, exclusiones_tecnicas=excluded,
        ids_duplicados=[k for k, n in ids.items() if n > 1], duplicados_exactos_entre_particiones=cross_duplicates,
        grupos_duplicados_exactos_totales=sum(len(v)>1 for v in hashes.values()),
        videos_entre_particiones=source_leaks, candidatos_entre_particiones=pid_leaks, referencias_usadas_como_consultas=reference_leaks,
        controles_tecnicos_coherentes=not any([bad_refs, problems, outdated, cross_duplicates, source_leaks, pid_leaks, reference_leaks, any(n>1 for n in ids.values())]),
        aprobaciones_humanas_importadas=status.get('referencias_aprobadas', 0),
        listo_como_dataset_validado=False,
        alcance='Auditoría técnica y de IDs declarados; no demuestra que dos IDs correspondan a personas distintas ni valida autenticidad. Se mantienen exclusiones y revisión humana pendiente.')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--salida', required=True, type=Path)
    args = parser.parse_args(); result = auditar()
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if not isinstance(v, list)}, ensure_ascii=False, indent=2))
    if not result['controles_tecnicos_coherentes']: raise SystemExit(1)
