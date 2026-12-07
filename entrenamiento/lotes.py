"""Preparación de lotes compatible con procesos de carga en Windows."""
from dataclasses import dataclass
from typing import Any
import torch

CLAVES = ('rostro_img','boca','audio_crudo','ref_rostro_img','ref_voz_crudo')

def texto_objetivo(fila:dict)->str:
    return fila['informe'].replace(fila['nombre'],'<nombre>')

@dataclass
class PreparadorLote:
    tokenizador:Any
    max_tokens:int

    def __post_init__(self):
        if self.max_tokens<2:raise ValueError('El informe necesita al menos dos posiciones de tokens')

    def __call__(self,lote):
        filas,entradas=zip(*lote)
        x={key:torch.stack([entrada[key] for entrada in entradas]) for key in CLAVES}
        objetivos=[self.tokenizador(texto_objetivo(f)).input_ids[:self.max_tokens-1]+[self.tokenizador.eos_token_id] for f in filas]
        clases=torch.tensor([f['clase'] for f in filas],dtype=torch.long)
        return filas,x,objetivos,clases
