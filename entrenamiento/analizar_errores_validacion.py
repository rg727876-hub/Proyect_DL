"""Resume errores de evaluaciones existentes, sin entrenar ni consultar test."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def analizar(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('split') != 'val' or data.get('test_utilizado'):
        raise ValueError('Este diagnóstico solo admite validación.')
    rows = data['predicciones']
    matrix = [[0] * 4 for _ in range(4)]
    ids = {}
    brier = 0.0
    bins = [[] for _ in range(10)]
    facial_correct = audio_correct = 0
    for r in rows:
        target, predicted = r['clase_objetivo'], r['clase_predicha']
        probabilities = r['probabilidades']
        if len(probabilities) != 4 or abs(sum(probabilities) - 1) > 1e-5:
            raise ValueError('Probabilidades incompatibles.')
        if not all(0 <= p <= 1 for p in probabilities):
            raise ValueError('Probabilidades no finitas o fuera de rango.')
        matrix[target][predicted] += 1
        correct = target == predicted
        group = ids.setdefault(r['persona_candidata'], {'muestras': 0, 'aciertos': 0})
        group['muestras'] += 1
        group['aciertos'] += int(correct)
        confidence = max(probabilities)
        bins[min(9, int(confidence * 10))].append((confidence, correct))
        brier += sum((p - int(i == target)) ** 2 for i, p in enumerate(probabilities))
        facial_correct += int((target in (1, 3)) == (predicted in (1, 3)))
        audio_correct += int((target in (2, 3)) == (predicted in (2, 3)))
    if matrix != data['matriz_confusion'] or len(rows) != data['muestras']:
        raise ValueError('Las predicciones no concuerdan con las métricas publicadas.')
    n = len(rows)
    classes = []
    for i in range(4):
        tp = matrix[i][i]
        support = sum(matrix[i])
        assigned = sum(row[i] for row in matrix)
        precision = tp / assigned if assigned else 0
        recall = tp / support if support else 0
        f1 = 2 * tp / (support + assigned) if support + assigned else 0
        classes.append(dict(clase=i, muestras=support, precision=precision, recall=recall, f1=f1))
    ece = sum(len(b) / n * abs(sum(x[0] for x in b) / len(b) - sum(x[1] for x in b) / len(b)) for b in bins if b)
    return dict(muestras=n, matriz_confusion=matrix, por_clase=classes,
                exactitud_facial=facial_correct / n, exactitud_audio=audio_correct / n,
                brier_multiclase=brier / n, ece_10_intervalos=ece,
                por_id=[dict(id_candidato=k, **v, exactitud=v['aciertos']/v['muestras']) for k, v in sorted(ids.items())],
                entrada_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--con', type=Path, required=True)
    parser.add_argument('--sin', type=Path, required=True)
    parser.add_argument('--salida', type=Path, required=True)
    args = parser.parse_args()
    result = {name: analizar(path) for name, path in [('con_referencias', args.con), ('sin_referencias', args.sin)]}
    result['alcance'] = ('Diagnóstico descriptivo sobre validación ya usada para selección; una semilla. '
        'ECE usa diez intervalos de confianza de igual anchura y Brier suma las cuatro clases. '
        'No se ajustaron probabilidades ni umbrales. Los IDs no son grupos demográficos verificados. '
        'No es evaluación final de test ni evidencia de calibración poblacional.')
    args.salida.mkdir(parents=True, exist_ok=True)
    (args.salida/'analisis_errores.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    with (args.salida/'errores_por_clase.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['modelo', 'clase', 'muestras', 'precision', 'recall', 'f1'])
        writer.writeheader()
        for name in ('con_referencias', 'sin_referencias'):
            writer.writerows(dict(modelo=name, **r) for r in result[name]['por_clase'])
    print(json.dumps({k: {x: result[k][x] for x in ('muestras','exactitud_facial','exactitud_audio','brier_multiclase','ece_10_intervalos')} for k in ('con_referencias','sin_referencias')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
