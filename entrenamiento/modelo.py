"""Arquitectura multimodal implementada en el proyecto para redactar el informe.
Los pesos del detector se entrenan desde cero. La detección facial del preprocesamiento
y los generadores de variantes neuronales sí utilizan modelos externos documentados.

Entrada por clip (la prepara el paso 3):
  rostro_img     [B,16,3,96,96] uint8   recortes del rostro (16 imágenes en 2 s)
  boca           [B,16,3,96,96] uint8   recortes de la boca
  audio_crudo    [B,32000] int16        audio del clip (2 s a 16 kHz)
  ref_rostro_img [B,3,96,96] uint8      rostro de la foto de referencia de la persona reclamada
  ref_voz_crudo  [B,48000] int16        3 s de voz de referencia

Arquitectura (todas las partes entrenables):
  CNN de rostro (5 bloques) ............ [B,16,d]
  CNN de boca (4 bloques) .............. [B,16,d]
  CNN de audio sobre log-mel propio .... [B,16,d]
  fusión por imagen + posición + Transformer temporal (2 capas, 4 cabezas) -> [B,16,d]
  2 tokens de referencia: [ref ‖ video ‖ coseno] para rostro y voz, con las mismas CNN -> [B,2,d]
  decodificador Transformer propio (3 capas) con atención cruzada a los 18 tokens -> informe
  cabeza auxiliar (4 clases) sobre el resumen temporal y, en la fusión corregida, los tokens de referencia

Preentrenamiento propio (03b_preentrenar.py): las tres CNN se pueden preentrenar con dos
tareas auxiliares sin etiquetas de manipulación, solo con clips reales de train:
  1) sincronía: ¿este audio corresponde a este video? (negativos: audio de otro clip o desplazado)
  2) identidad: ¿este rostro/voz es de la misma persona que la referencia?
Esos pesos permiten comparar congelar capas (extracción de características) con ajuste fino.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

MEDIA = (0.485, 0.456, 0.406)  # normalización fija por canal (estadísticas de imágenes naturales)
DESV = (0.229, 0.224, 0.225)
CODIFICADORES = ("boca", "cnn_rostro", "cnn_audio")


# ====================== redes propias ======================

class CNNPropia(nn.Module):
    """CNN de imagen: bloques conv 3×3 (paso 2) + BatchNorm + GELU, pooling global y Linear.

    Recibe [B,T,3,H,W] uint8 (o [B,3,H,W]) y devuelve [B,T,dim] (o [B,dim])."""

    def __init__(self, dim: int, canales=(32, 64, 128, 256)):
        super().__init__()

        def bloque(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.GELU())

        capas, c = [], 3
        for o in canales:
            capas.append(bloque(c, o))
            c = o
        self.red = nn.Sequential(*capas, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, dim))
        self.register_buffer("media", torch.tensor(MEDIA).view(1, 3, 1, 1))
        self.register_buffer("desv", torch.tensor(DESV).view(1, 3, 1, 1))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        sin_tiempo = img.dim() == 4
        if sin_tiempo:
            img = img[:, None]
        b, t = img.shape[:2]
        x = img.flatten(0, 1).float() / 255
        x = (x - self.media) / self.desv
        y = self.red(x).view(b, t, -1)
        return y[:, 0] if sin_tiempo else y


def banco_mel(n_fft: int, n_mels: int, sr: int) -> torch.Tensor:
    """Filtros triangulares en escala mel (fórmula HTK), [n_mels, n_fft//2+1]."""
    mel = lambda f: 2595 * math.log10(1 + f / 700)  # noqa: E731
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    puntos = torch.linspace(mel(0), mel(sr / 2), n_mels + 2)
    f = torch.tensor([hz(float(m)) for m in puntos])
    bins = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    filtros = torch.zeros(n_mels, len(bins))
    for i in range(n_mels):
        izq, cen, der = f[i], f[i + 1], f[i + 2]
        subida = (bins - izq) / (cen - izq)
        bajada = (der - bins) / (der - cen)
        filtros[i] = torch.clamp(torch.minimum(subida, bajada), min=0)
    return filtros


class CNNAudioPropia(nn.Module):
    """Espectrograma log-mel (calculado aquí con torch.stft) + CNN 2D -> [B,pasos,dim].

    Recibe el audio crudo [B,N] (int16, o float en [-1,1]) a 16 kHz."""

    def __init__(self, dim: int, sr: int = 16000, n_mels: int = 64, pasos: int = 16):
        super().__init__()
        self.n_fft, self.hop, self.pasos = 400, 160, pasos  # ventana de 25 ms, salto de 10 ms
        self.register_buffer("ventana", torch.hann_window(self.n_fft))
        self.register_buffer("mel", banco_mel(self.n_fft, n_mels, sr))

        def bloque(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, (2, 1), 1), nn.BatchNorm2d(o), nn.GELU())

        self.cnn = nn.Sequential(bloque(1, 32), bloque(32, 64), bloque(64, 128), bloque(128, 128))
        self.salida = nn.Linear(128, dim)

    def espectrograma(self, a: torch.Tensor) -> torch.Tensor:
        es_int = not a.is_floating_point()
        a = a.float()
        if es_int:
            a = a / 32768
        s = torch.stft(a, self.n_fft, self.hop, window=self.ventana, return_complex=True).abs() ** 2
        m = torch.log(self.mel @ s + 1e-6)  # [B, n_mels, frames]
        return (m - m.mean(dim=(1, 2), keepdim=True)) / (m.std(dim=(1, 2), keepdim=True) + 1e-5)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        h = self.cnn(self.espectrograma(a)[:, None])  # [B,128,mels/16,frames]
        h = h.mean(2)  # promedio en frecuencia -> [B,128,frames]
        h = F.adaptive_avg_pool1d(h, self.pasos).transpose(1, 2)  # [B,pasos,128]
        return self.salida(h)


# ====================== parte audiovisual ======================

class Audiovisual(nn.Module):
    def __init__(self, cfg_modelo: dict, imagenes: int = 16, usar_referencias: bool = True):
        super().__init__()
        d = cfg_modelo["dim"]
        self.usar_referencias = usar_referencias
        # False mantiene la semántica de checkpoints anteriores. Los experimentos
        # nuevos activan esta conexión explícitamente en su configuración.
        self.fusion_referencias_clasificador = cfg_modelo.get('fusion_referencias_clasificador', False)
        self.boca = CNNPropia(d)
        self.cnn_rostro = CNNPropia(d, (32, 64, 128, 256, 256))
        self.cnn_audio = CNNAudioPropia(d, pasos=imagenes)
        self.fusion = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.LayerNorm(d))
        self.posicion = nn.Parameter(torch.randn(1, imagenes, d) * 0.02)
        capa = nn.TransformerEncoderLayer(d, cfg_modelo["cabezas"], 4 * d, cfg_modelo["dropout"],
                                          batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(capa, cfg_modelo["capas_temporales"], enable_nested_tensor=False)
        self.ref_rostro = nn.Sequential(nn.Linear(2 * d + 1, d), nn.GELU(), nn.LayerNorm(d))
        self.ref_voz = nn.Sequential(nn.Linear(2 * d + 1, d), nn.GELU(), nn.LayerNorm(d))
        self.auxiliar = nn.Linear(d, 4)

    def codificar(self, x: dict):
        """Las tres CNN: rostro, boca y audio, cada una [B,16,d]."""
        return self.cnn_rostro(x["rostro_img"]), self.boca(x["boca"]), self.cnn_audio(x["audio_crudo"])

    def forward(self, x: dict):
        r, b, a = self.codificar(x)
        temporal = self.temporal(self.fusion(torch.cat([r, b, a], -1)) + self.posicion)  # [B,16,d]
        if self.usar_referencias:
            e_ref_r, e_vid_r = self.cnn_rostro(x["ref_rostro_img"]), r.mean(1)
            e_ref_v, e_vid_v = self.cnn_audio(x["ref_voz_crudo"]).mean(1), a.mean(1)
            en_r = torch.cat([e_ref_r, e_vid_r, F.cosine_similarity(e_ref_r, e_vid_r, dim=-1)[:, None]], -1)
            en_v = torch.cat([e_ref_v, e_vid_v, F.cosine_similarity(e_ref_v, e_vid_v, dim=-1)[:, None]], -1)
        else:
            # No pasar referencias vacías por las CNN: alterarían las estadísticas
            # de BatchNorm del video/audio aunque sus representaciones se anulen.
            en_r=r.new_zeros((r.shape[0],2*r.shape[-1]+1))
            en_v=a.new_zeros((a.shape[0],2*a.shape[-1]+1))
        tokens = torch.cat([temporal, self.ref_rostro(en_r)[:, None], self.ref_voz(en_v)[:, None]], 1)  # [B,18,d]
        resumen = temporal.mean(1)
        if self.usar_referencias and self.fusion_referencias_clasificador:
            resumen = (resumen + tokens[:, -2] + tokens[:, -1]) / 3
        return tokens, self.auxiliar(resumen)

    def clasificar(self, x: dict) -> torch.Tensor:
        return self.forward(x)[1]


# ====================== preentrenamiento propio (tareas auxiliares) ======================

class Preentreno(nn.Module):
    """Tareas auxiliares para preentrenar las CNN propias con clips reales (sin etiquetas de manipulación).

    sincronía: un clasificador sobre [rostro, boca, audio] por imagen decide si el audio
               corresponde al video (1) o no (0: audio de otro clip o desplazado).
    identidad: similitud coseno escalada entre el clip y la referencia (misma persona o no),
               para el rostro y para la voz."""

    def __init__(self, av: Audiovisual, d: int):
        super().__init__()
        self.av = av
        self.sincronia = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1))
        self.escala = nn.Parameter(torch.tensor(10.0))
        self.sesgo = nn.Parameter(torch.tensor(-5.0))

    def logit_sincronia(self, r, b, a):
        return self.sincronia(torch.cat([r, b, a], -1)).mean(1).squeeze(-1)

    def logit_identidad(self, e1, e2):
        return F.cosine_similarity(e1, e2, dim=-1) * self.escala + self.sesgo


# ====================== vocabulario propio ======================

class TokenizadorPropio:
    """Vocabulario de palabras construido con los informes de train.

    El nombre de la persona reclamada se reemplaza por <nombre> (se conoce por la entrada)
    y se vuelve a poner al final."""

    propio = True
    ESPECIALES = ["<pad>", "<bos>", "<eos>", "<unk>", "<nombre>"]
    PATRON = re.compile(r"<nombre>|\w+|[^\w\s]")

    def __init__(self, vocab: list[str]):
        self.vocab = vocab
        self.indice = {t: i for i, t in enumerate(vocab)}
        self.pad_token_id, self.bos_token_id, self.eos_token_id, self.unk_token_id = 0, 1, 2, 3

    @classmethod
    def construir(cls, textos: list[str], min_frec: int = 1) -> "TokenizadorPropio":
        from collections import Counter
        c = Counter(t for x in textos for t in cls.PATRON.findall(x) if t not in cls.ESPECIALES)
        return cls(cls.ESPECIALES + sorted(t for t, n in c.items() if n >= min_frec))

    def __call__(self, texto: str):
        return SimpleNamespace(input_ids=[self.indice.get(t, self.unk_token_id) for t in self.PATRON.findall(texto)])

    def __len__(self):
        return len(self.vocab)

    def decodificar(self, ids) -> str:
        palabras = []
        for i in ids:
            i = int(i)
            if i == self.eos_token_id:
                break
            if i in (self.pad_token_id, self.bos_token_id):
                continue
            palabras.append(self.vocab[i] if i < len(self.vocab) else "<unk>")
        t = " ".join(palabras)
        t = re.sub(r"\s+([.,;:)])", r"\1", t)
        return re.sub(r"\(\s+", "(", t)

    def batch_decode(self, lotes, skip_special_tokens=True):
        return [self.decodificar(ids) for ids in lotes]

    def guardar(self, p: Path) -> None:
        Path(p).write_text(json.dumps(self.vocab, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def cargar(cls, p: Path) -> "TokenizadorPropio":
        return cls(json.loads(Path(p).read_text(encoding="utf-8")))


# ====================== modelo completo ======================

class InformePropio(nn.Module):
    """Parte audiovisual + decodificador Transformer propio (atención cruzada a los 18 tokens)."""

    def __init__(self, tok: TokenizadorPropio, cfg_modelo: dict, imagenes: int = 16, usar_referencias: bool = True):
        super().__init__()
        cd = cfg_modelo.get("decodificador", {})
        d = cfg_modelo["dim"]
        self.tok, self.max_tokens = tok, cfg_modelo["max_tokens_informe"]
        self.av = Audiovisual(cfg_modelo, imagenes, usar_referencias)
        self.pos_memoria = nn.Parameter(torch.randn(1, imagenes + 2, d) * 0.02)
        self.emb = nn.Embedding(len(tok), d, padding_idx=tok.pad_token_id)
        nn.init.normal_(self.emb.weight, std=d ** -0.5)  # escala estable con pesos compartidos
        with torch.no_grad():
            self.emb.weight[tok.pad_token_id].zero_()
        self.pos = nn.Embedding(self.max_tokens + 1, d)
        capa = nn.TransformerDecoderLayer(d, cd.get("cabezas", 4), 4 * d, cd.get("dropout", 0.1),
                                          batch_first=True, norm_first=True)
        self.decodificador = nn.TransformerDecoder(capa, cd.get("capas", 3))
        self.norma = nn.LayerNorm(d)
        self.salida = nn.Linear(d, len(tok), bias=False)
        self.salida.weight = self.emb.weight  # pesos compartidos entre entrada y salida
        self.pesos_clase: torch.Tensor | None = None  # desbalance de clases (los fija 04_entrenar.py)
        self.congelados: tuple[str, ...] = ()

    # ----- congelamiento de capas (estrategia "congelado") -----
    def congelar(self, nombres=CODIFICADORES) -> None:
        """Congela las CNN indicadas: sin gradiente y con BatchNorm en modo evaluación."""
        self.congelados = tuple(nombres)
        for n in self.congelados:
            for p in getattr(self.av, n).parameters():
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        for n in self.congelados:  # las capas congeladas no actualizan sus estadísticas de BatchNorm
            getattr(self.av, n).eval()
        return self

    def clasificar(self, x: dict) -> torch.Tensor:
        return self.av.clasificar(x)

    def _decodificar(self, memoria, ids):
        t = ids.shape[1]
        h = self.emb(ids) * math.sqrt(self.emb.embedding_dim) + self.pos(torch.arange(t, device=ids.device))
        causal = torch.triu(torch.full((t, t), float("-inf"), device=ids.device), 1)
        relleno = torch.zeros(ids.shape, device=ids.device).masked_fill(ids == self.tok.pad_token_id, float("-inf"))
        h = self.decodificador(h, memoria, tgt_mask=causal, tgt_key_padding_mask=relleno)
        return self.salida(self.norma(h))

    def forward(self, x: dict, objetivos, clase=None, peso_aux=0.2):
        tokens, logits_aux = self.av(x)
        memoria = tokens + self.pos_memoria
        b, disp = len(objetivos), tokens.device
        largo = max(len(o) for o in objetivos)
        entrada = torch.full((b, largo), self.tok.pad_token_id, dtype=torch.long, device=disp)
        meta = torch.full((b, largo), -100, dtype=torch.long, device=disp)
        for i, o in enumerate(objetivos):
            o = torch.tensor(o, device=disp)
            entrada[i, 0] = self.tok.bos_token_id
            entrada[i, 1:len(o)] = o[:-1]
            meta[i, :len(o)] = o
        logits = self._decodificar(memoria, entrada)
        perdida_texto = F.cross_entropy(logits.float().flatten(0, 1), meta.flatten(), ignore_index=-100)
        perdida_aux = (F.cross_entropy(logits_aux.float(), clase, weight=self.pesos_clase)
                       if clase is not None else torch.zeros((), device=disp))
        return perdida_texto + peso_aux * perdida_aux, perdida_texto.detach(), perdida_aux.detach(), logits_aux

    @torch.no_grad()
    def redactar(self, x: dict, max_new_tokens: int | None = None):
        """Decodificación voraz (greedy) hasta <eos>."""
        tokens, logits_aux = self.av(x)
        memoria = tokens + self.pos_memoria
        b, disp = tokens.shape[0], tokens.device
        ids = torch.full((b, 1), self.tok.bos_token_id, dtype=torch.long, device=disp)
        terminado = torch.zeros(b, dtype=torch.bool, device=disp)
        for _ in range(min(max_new_tokens or self.max_tokens, self.max_tokens)):
            sig = self._decodificar(memoria, ids)[:, -1].argmax(-1)
            sig = torch.where(terminado, torch.full_like(sig, self.tok.pad_token_id), sig)
            ids = torch.cat([ids, sig[:, None]], 1)
            terminado |= sig == self.tok.eos_token_id
            if terminado.all():
                break
        return [t.strip() for t in self.tok.batch_decode(ids[:, 1:].tolist())], logits_aux.softmax(-1)
