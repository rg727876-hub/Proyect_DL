"""Integridad de un paquete revisado; no certifica identidad ni autenticidad."""
import csv,hashlib,json
from pathlib import Path


def sha256(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def comprobar_paquete(dataset):
    dataset=Path(dataset).resolve();receipt=dataset/'trazabilidad.json'
    if not receipt.is_file():raise ValueError('Falta el paquete revisado: usa exportar_dataset75_validado.py; los candidatos y el ZIP heredado no se activan directamente.')
    report=json.loads(receipt.read_text(encoding='utf-8'))
    required={'manifest.csv','personas.csv','particion.csv','videos_referencia.csv','revision_referencias.csv','revision_clips.csv'}
    files=report.get('archivos_sha256',{})
    if report.get('version_formato')!=1 or not required<=set(files):raise ValueError('Falta el inventario de integridad del paquete; vuelve a exportarlo con el código actual.')
    for relative,expected in files.items():
        path=(dataset/relative).resolve()
        if not path.is_relative_to(dataset) or not path.is_file() or sha256(path)!=expected:
            raise ValueError('Archivo distinto del paquete revisado: '+relative)
    with (dataset/'manifest.csv').open(encoding='utf-8-sig',newline='') as source:
        rows=list(csv.DictReader(source))
    if not rows or len(rows)!=report.get('clips'):raise ValueError('Número de clips inconsistente con la exportación')
    for row in rows:
        path=(dataset/row['ruta']).resolve()
        if not path.is_relative_to(dataset) or not path.is_file() or sha256(path)!=row.get('sha256_video'):
            raise ValueError('Video cambiado o ausente: '+row['ruta'])
        if row.get('origen')!='base_aceptada_por_revisor' or row.get('etiqueta')!='0' or row.get('clase')!='real' or not row.get('evidencia_autenticidad','').strip():
            raise ValueError('Muestra sin evidencia de aceptación de base: '+row['ruta'])
    return dict(clips=len(rows),personas=report['personas'],trazabilidad_sha256=sha256(receipt),
                limite='Integridad de archivos y aceptaciones declaradas; no certificación automática de autenticidad.')
