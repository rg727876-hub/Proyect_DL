"""Comprueba correcciones y respaldos con ondas sintéticas, sin personas."""
import contextlib
import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

import reparar_voz_candidata as repair


class ReparacionVoz(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='g7_reparacion_sintetica_')
        self.root=Path(self.temp.name)
        self.folder=self.root/'data/referencias/p000';self.folder.mkdir(parents=True)
        self.old=b'referencia anterior sintetica'
        (self.folder/'voz.wav').write_bytes(self.old)
        self.meta=self.root/'data/videos_referencia.csv'
        self.meta.write_text('persona_id,video_id,voz_inicio_s,voz_ratio_habla,verificar_manual,notas\np000,synthetic01,1,0,1,Fixture sintetica\n',encoding='utf-8')
        self.source=self.root/'fuente.wav'
        values=np.random.default_rng(42).integers(-3000,3000,80000,dtype=np.int16)
        with wave.open(str(self.source),'wb') as wav:
            wav.setparams((1,2,16000,0,'NONE','not compressed'));wav.writeframes(values.tobytes())
        self.argv=['repair','--persona','p000','--video-id','synthetic01','--fuente-wav',str(self.source)]

    def tearDown(self):self.temp.cleanup()

    def run_repair(self,args,speech=True):
        def mask(path,vad):
            with wave.open(str(path),'rb') as wav:n=wav.getnframes()
            return np.full(n,speech,dtype=bool)
        with patch.object(repair,'ROOT',self.root),patch.object(repair,'reference_version',return_value='version_sintetica'),patch.object(repair,'cargar_vad',return_value=None),patch.object(repair,'mascara_habla',side_effect=mask),patch('sys.argv',args),contextlib.redirect_stdout(io.StringIO()):
            repair.main()

    def test_proposal_does_not_change_reference(self):
        self.run_repair(self.argv)
        self.assertEqual((self.folder/'voz.wav').read_bytes(),self.old)
        self.assertFalse((self.root/'data/revision_referencias/respaldos').exists())

    def test_apply_keeps_backup_and_does_not_approve(self):
        context=self.root/'data/revision_referencias/p000_contexto.mp4'
        context.parent.mkdir(parents=True);context.write_bytes(b'contexto sintetico anterior')
        self.run_repair(self.argv+['--aplicar'])
        record=json.loads((context.parent/'p000_correccion_voz.json').read_text(encoding='utf-8'))
        backup=Path(record['respaldo'])
        self.assertEqual((backup/'voz_anterior.wav').read_bytes(),self.old)
        self.assertEqual((backup/'contexto_anterior.mp4').read_bytes(),b'contexto sintetico anterior')
        self.assertFalse(context.exists())
        self.assertFalse(record['hablante_confirmado'])
        self.assertFalse(record['autenticidad_confirmada'])
        self.assertEqual(repair.sha(self.folder/'voz.wav'),record['voz_nueva_sha256'])
        with wave.open(str(self.source),'rb') as wav:
            wav.setpos(16000);expected=wav.readframes(48000)
        with wave.open(str(self.folder/'voz.wav'),'rb') as wav:self.assertEqual(wav.readframes(48000),expected)

    def test_no_speech_leaves_files_intact(self):
        original=self.meta.read_bytes()
        with self.assertRaises(SystemExit):self.run_repair(self.argv+['--aplicar'],speech=False)
        self.assertEqual((self.folder/'voz.wav').read_bytes(),self.old)
        self.assertEqual(self.meta.read_bytes(),original)

    def test_query_source_is_rejected(self):
        prep=self.root/'data/preparacion_75';prep.mkdir(parents=True)
        (prep/'manifiesto_provisional.csv').write_text('video_id\nsynthetic01\n',encoding='utf-8')
        with self.assertRaises(SystemExit):self.run_repair(self.argv+['--aplicar'])
        self.assertEqual((self.folder/'voz.wav').read_bytes(),self.old)


if __name__=='__main__':unittest.main()
