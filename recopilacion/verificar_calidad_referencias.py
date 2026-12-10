"""Pruebas de calidad con imágenes y ondas sintéticas; no revisa personas."""
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from calidad_referencias import inspeccionar


class CalidadReferencias(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='g7_calidad_sintetica_')
        self.folder = Path(self.temp.name)
        image = np.random.default_rng(42).integers(0,256,(96,96,3),dtype=np.uint8)
        for n in range(1,4):
            self.assertTrue(cv2.imwrite(str(self.folder/f'ref_{n}.jpg'),image))
        self.write_audio()

    def tearDown(self):
        self.temp.cleanup()

    def write_audio(self, channels=1, seconds=3, saturation=False):
        n=int(seconds*16000)
        signal=np.full(n,32767,dtype='<i2') if saturation else (3200*np.sin(np.arange(n)*.08)).astype('<i2')
        with wave.open(str(self.folder/'voz.wav'),'wb') as wav:
            wav.setparams((channels,2,16000,0,'NONE','not compressed'))
            wav.writeframes(np.repeat(signal,channels).tobytes())

    def inspect(self, speech=True):
        # El control evalúa archivos. No se atribuye habla real a una onda sintética.
        with patch('filtrar.mascara_habla',return_value=np.full(48000,speech,dtype=bool)):
            return inspeccionar(self.folder,None)

    def test_valid_readable_files(self):
        self.assertTrue(self.inspect()['apta_tecnicamente'])

    def test_missing_or_corrupt_photo(self):
        (self.folder/'ref_3.jpg').write_bytes(b'archivo roto')
        self.assertFalse(self.inspect()['apta_tecnicamente'])

    def test_non_speech(self):
        self.assertFalse(self.inspect(False)['apta_tecnicamente'])

    def test_wrong_channels(self):
        self.write_audio(channels=2)
        self.assertFalse(self.inspect()['apta_tecnicamente'])

    def test_short_voice(self):
        self.write_audio(seconds=1)
        self.assertFalse(self.inspect()['apta_tecnicamente'])

    def test_saturated_voice(self):
        self.write_audio(saturation=True)
        self.assertFalse(self.inspect()['apta_tecnicamente'])

    def test_truncated_voice(self):
        path=self.folder/'voz.wav'
        path.write_bytes(path.read_bytes()[:100])
        self.assertFalse(self.inspect()['apta_tecnicamente'])


if __name__=='__main__':
    unittest.main()
