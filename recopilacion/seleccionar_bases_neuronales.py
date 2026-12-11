"""Selecciona clips auditados para un experimento provisional, sin activar datos validados."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    text = path.read_text(encoding='utf-8-sig')
    return list(csv.DictReader(io.StringIO(text), delimiter=';' if text.splitlines()[0].count(';') > 1 else ','))


def seleccionar(cantidad=2):
    rows = read_csv(ROOT/'data/preparacion_75/manifiesto_provisional.csv')
    audits = {r['clip_id']: r for r in (json.loads(line) for line in
        (ROOT/'data/preparacion_75/validacion_medios.jsonl').read_text(encoding='utf-8').splitlines() if line.strip())}
    refs = read_csv(ROOT/'data/videos_referencia.csv')
    reference_ids = {r['video_id'] for r in refs}
    quality = {r['persona_id']: r for r in json.loads((ROOT/'data/revision_referencias/calidad_referencias.json').read_text(encoding='utf-8'))['referencias']}
    source_splits, person_splits = {}, {}
    for r in rows:
        for key, table in [(r['video_id'], source_splits), (r['persona_id_candidata'], person_splits)]:
            if table.setdefault(key, r['split_propuesto']) != r['split_propuesto']:
                raise ValueError('Fuente o candidato compartido entre particiones.')
    people = defaultdict(list)
    reasons = Counter()
    for r in rows:
        if r['split_propuesto'] not in ('train', 'val'):
            continue  # Test se conserva cerrado, incluso en esta selección.
        pid = r['persona_id_candidata']
        a = audits.get(r['clip_id'], {})
        p = ROOT/r['archivo']
        if r['video_id'] in reference_ids:
            reasons['video_usado_como_referencia'] += 1; continue
        if not a.get('lectura_ok') or a.get('encuadre_revisar', True) or not quality.get(pid, {}).get('apta_tecnicamente'):
            reasons['calidad_tecnica'] += 1; continue
        if not p.is_file() or p.stat().st_size != a.get('bytes') or p.stat().st_mtime_ns != a.get('mtime_ns'):
            reasons['auditoria_ausente_o_desactualizada'] += 1; continue
        people[pid].append(r)
    selected, source_hashes = [], set()
    for pid, candidates in sorted(people.items()):
        # Prioriza fuentes distintas y separa al menos seis segundos dentro de una fuente.
        candidates.sort(key=lambda r: hashlib.sha256(('42/'+r['clip_id']).encode()).hexdigest())
        chosen = []
        while candidates and len(chosen) < cantidad:
            r = min(candidates, key=lambda r: sum(c['video_id'] == r['video_id'] for c in chosen))
            candidates.remove(r)
            if any(c['video_id'] == r['video_id'] and abs(float(c['inicio_s']) - float(r['inicio_s'])) < 6 for c in chosen):
                continue
            path = ROOT/r['archivo']; hashed = digest(path)
            if hashed in source_hashes:
                reasons['duplicado_exacto'] += 1; continue
            chosen.append(r); source_hashes.add(hashed)
            selected.append(dict(base_id=r['clip_id'], persona_candidata=pid, split=r['split_propuesto'],
                video_id=r['video_id'], archivo=str(path), sha256_video=hashed,
                sha256_foto=digest(ROOT/'data/referencias'/pid/'ref_1.jpg'),
                sha256_voz=digest(ROOT/'data/referencias'/pid/'voz.wav'),
                etiqueta_autenticidad='no_verificada', identidad_verificada=False))
            if len(chosen) == cantidad: break
    return dict(provisional=True, semilla=42, bases=selected, exclusiones=dict(reasons),
        conteos=dict(Counter(r['split'] for r in selected)),
        personas=dict(Counter(person_splits[p] for p in people)),
        personas_test_no_utilizadas=sorted(p for p, s in person_splits.items() if s == 'test'),
        alcance='Intervenciones añadidas a fuentes provisionales. Sin aprobación automática de identidades ni autenticidad.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--por-persona', type=int, default=2)
    parser.add_argument('--salida', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.por_persona <= 10: parser.error('Usar entre 1 y 10 clips por candidato.')
    result = seleccionar(args.por_persona)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'bases'}, ensure_ascii=False, indent=2))
