"""Comprueba conexión real de referencias y compatibilidad con la arquitectura anterior."""
import unittest
import torch
from modelo import Audiovisual


class Fusion(unittest.TestCase):
    def test_referencias_con_gradiente_y_ablacion_independiente(self):
        torch.set_num_threads(2);torch.manual_seed(17)
        cfg=dict(dim=32,cabezas=4,dropout=0.,capas_temporales=1,fusion_referencias_clasificador=True)
        model=Audiovisual(cfg).eval()
        x=dict(rostro_img=torch.randint(0,256,(1,16,3,96,96),dtype=torch.uint8),boca=torch.randint(0,256,(1,16,3,96,96),dtype=torch.uint8),
            audio_crudo=torch.randint(-30000,30000,(1,32000),dtype=torch.int16),
            ref_rostro_img=(torch.rand(1,3,96,96)*255).requires_grad_(),ref_voz_crudo=(torch.rand(1,48000)*2-1).requires_grad_())
        logits=model(x)[1];logits[0,0].backward()
        self.assertGreater(float(x['ref_rostro_img'].grad.abs().sum()),0)
        self.assertGreater(float(x['ref_voz_crudo'].grad.abs().sum()),0)
        changed={**x,'ref_rostro_img':torch.zeros_like(x['ref_rostro_img']),'ref_voz_crudo':torch.zeros_like(x['ref_voz_crudo'])}
        with torch.no_grad():
            self.assertFalse(torch.allclose(model(x)[1],model(changed)[1]))
            model.usar_referencias=False
            torch.testing.assert_close(model(x)[1],model(changed)[1],rtol=0,atol=0)
            model.usar_referencias=True;model.fusion_referencias_clasificador=False
            torch.testing.assert_close(model(x)[1],model(changed)[1],rtol=0,atol=0)


if __name__=='__main__':unittest.main(verbosity=2)
