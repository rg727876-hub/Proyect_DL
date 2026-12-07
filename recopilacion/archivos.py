"""Lectura de los CSV del proyecto con coma o punto y coma."""
import csv
import io
from pathlib import Path

def read(path):
    path=Path(path)
    if not path.exists():return []
    text=path.read_text(encoding="utf-8-sig")
    lines=text.splitlines()
    if not lines:return []
    sep=";" if lines[0].count(";")>lines[0].count(",") else ","
    return list(csv.DictReader(io.StringIO(text),delimiter=sep))
