"""Ejemplo de carga del paquete dataset_v3 en la máquina de entrenamiento (PyTorch).

Requisitos en esa máquina:  pip install torch torchvision torchaudio av pandas
(torchvision.io.read_video necesita PyAV para leer video + audio).

Cada elemento devuelve:
  video  : tensor float [T, 3, H, W] en 0..1 (50 frames = 2 s a 25 fps)
  audio  : tensor float [1, 32000] (2 s a 16 kHz, mono)
  etiqueta: 0 = real, 1 = falso (por ahora TODO el paquete es real; los falsos se agregan después)
  persona_id: identidad (para análisis por persona; nunca cruza splits)

Uso:
  from cargar_dataset import ClipsDataset
  train = ClipsDataset("dataset_v3", "train")
  video, audio, y, pid = train[0]
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.io import read_video

FRAMES = 50
MUESTRAS_AUDIO = 32000


class ClipsDataset(Dataset):
    def __init__(self, raiz: str | Path, split: str, transform=None):
        self.raiz = Path(raiz)
        m = pd.read_csv(self.raiz / "manifest.csv")
        self.filas = m[m["split"] == split].reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filas)

    def __getitem__(self, i):
        f = self.filas.iloc[i]
        video, audio, _ = read_video(str(self.raiz / f["ruta"]), pts_unit="sec", output_format="TCHW")
        video = video.float() / 255.0
        video = video[:FRAMES] if len(video) >= FRAMES else torch.cat(
            [video, video[-1:].repeat(FRAMES - len(video), 1, 1, 1)])
        audio = audio[:1, :MUESTRAS_AUDIO].float()
        if audio.shape[1] < MUESTRAS_AUDIO:
            audio = torch.nn.functional.pad(audio, (0, MUESTRAS_AUDIO - audio.shape[1]))
        if self.transform:
            video = self.transform(video)
        return video, audio, int(f["etiqueta"]), f["persona_id"]


if __name__ == "__main__":
    import sys
    ds = ClipsDataset(sys.argv[1] if len(sys.argv) > 1 else ".", "train")
    v, a, y, p = ds[0]
    print(len(ds), v.shape, a.shape, y, p)
