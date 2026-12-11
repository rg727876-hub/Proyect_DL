"""Pruebas con los pesos reales y medios locales. Ejecutar desde la raíz del repositorio."""
import json
import os
import tempfile
import unittest
import torch
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from .servidor import app

ROOT = Path(__file__).resolve().parents[1]


class WebReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()
        trace = json.loads((ROOT/'entrenamiento/salidas/piloto_PROVISIONAL_20261207_200217/trazabilidad.json').read_text(encoding='utf-8'))
        cls.source = next(r for r in trace['bases'] if r['split'] == 'val')

    @classmethod
    def tearDownClass(cls): cls.client_context.__exit__(None, None, None)

    def test_01_arranque_y_pagina(self):
        self.assertEqual(self.client.get('/health').json()['estado'], 'listo')
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn('Contrasta las señales', response.text)
        self.assertIn("frame-ancestors 'none'", response.headers['Content-Security-Policy'])

    def test_02_clave_antes_de_procesar_cargas(self):
        with patch.dict(os.environ, {'APP_TOKEN': 'clave_solo_pruebas'}):
            self.assertEqual(self.client.get('/api/modelo').status_code, 401)
            self.assertEqual(self.client.post('/api/analizar').status_code, 401)
            self.assertEqual(self.client.get('/api/modelo', headers={'Authorization': 'Bearer clave_solo_pruebas'}).status_code, 200)

    def test_03_cuatro_ejemplos_reales(self):
        for c in range(4):
            response = self.client.post('/api/demo/'+str(c))
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertAlmostEqual(sum(result['probabilidades']), 1., places=5)
            self.assertEqual(result['clase_intervencion_registrada'], c)
            self.assertTrue(result['provisional'])
            self.assertNotIn('autenticidad_verificada', result)

    def carga(self, inicio='0', invalid=False):
        pid = self.source['persona_candidata']
        with open(self.source['archivo'], 'rb') as video, open(ROOT/'recopilacion/data/referencias'/pid/'ref_1.jpg', 'rb') as photo, open(ROOT/'recopilacion/data/referencias'/pid/'voz.wav', 'rb') as voice:
            return self.client.post('/api/analizar', data={'inicio': inicio}, files={
                'video': ('clip.mp4', b'archivo ilegible' if invalid else video, 'video/mp4'),
                'foto': ('foto.jpg', photo, 'image/jpeg'), 'voz': ('voz.wav', voice, 'audio/wav')})

    def test_04_carga_completa_y_limpieza(self):
        before = set(Path(tempfile.gettempdir()).glob('g7_*'))
        response = self.carga()
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertFalse(result['archivos_conservados'])
        self.assertGreaterEqual(result['calidad_entrada']['imagenes_con_rostro'], 12)
        self.assertFalse(result['calidad_entrada']['identidad_verificada'])
        self.assertEqual(before, set(Path(tempfile.gettempdir()).glob('g7_*')))

    def test_05_errores_no_generan_predicciones(self):
        for inicio in ('-1', 'nan', '9999'):
            response = self.carga(inicio)
            self.assertEqual(response.status_code, 422, response.text)
            self.assertNotIn('probabilidades', response.json())
        self.assertEqual(self.carga(invalid=True).status_code, 422)
        self.assertEqual(self.client.post('/api/demo/6').status_code, 404)

    def test_06_limite_de_carga(self):
        response = self.client.post('/api/analizar', content=b'x', headers={'Content-Length': str(49*1024*1024)})
        self.assertEqual(response.status_code, 413, response.text)

    def test_07_no_acepta_pesos_del_usuario(self):
        response = self.client.post('/api/analizar', files={'video': ('riesgo.pt', b'x'), 'foto': ('foto.jpg', b'x'), 'voz': ('voz.wav', b'x')})
        self.assertEqual(response.status_code, 422)

    def test_08_concurrencia_limitada(self):
        lock = app.state.ocupado
        self.client.portal.call(lock.acquire)
        try: self.assertEqual(self.client.post('/api/demo/0').status_code, 429)
        finally: self.client.portal.call(lock.release)

    def test_09_carga_fragmentada_sin_content_length(self):
        def chunks():
            yield b'--limite\r\nContent-Disposition: form-data; name="video"; filename="clip.mp4"\r\nContent-Type: video/mp4\r\n\r\n'
            for _ in range(49):yield b'x'*(1024*1024)
            yield b'\r\n--limite--\r\n'
        response=self.client.post('/api/analizar',content=chunks(),headers={'Content-Type':'multipart/form-data; boundary=limite'})
        self.assertEqual(response.status_code,413,response.text)

    def test_10_comparacion_ignora_referencias(self):
        base=app.state.motor_base
        if base is None:self.skipTest('Modelo de comparación no configurado en esta ejecución.')
        sample=torch.load(app.state.motor.folder/'ejemplos/0.pt',weights_only=True,map_location='cpu')
        first=base.predecir(sample)
        changed={**sample,'ref_rostro_img':torch.zeros_like(sample['ref_rostro_img']),'ref_voz_crudo':torch.zeros_like(sample['ref_voz_crudo'])}
        self.assertEqual(first['probabilidades'],base.predecir(changed)['probabilidades'])
        result=self.client.post('/api/demo/0').json()
        self.assertIn('comparacion_sin_referencias',result)
        self.assertAlmostEqual(sum(result['comparacion_sin_referencias']['probabilidades']),1.,places=5)


if __name__ == '__main__': unittest.main(verbosity=2)
