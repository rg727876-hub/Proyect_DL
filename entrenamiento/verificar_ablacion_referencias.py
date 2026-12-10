"""Comprueba que una ablación no lea referencias ni altere BatchNorm con ellas."""
import unittest
import torch
from modelo import InformePropio,TokenizadorPropio


class AblacionReferencias(unittest.TestCase):
    def test_sin_referencias_no_las_codifica_y_no_depende_de_ellas(self):
        torch.set_num_threads(2);torch.manual_seed(42)
        tok=TokenizadorPropio.construir(['Prueba de independencia de referencias.'])
        cfg=dict(dim=64,capas_temporales=1,cabezas=4,dropout=0.,max_tokens_informe=32,decodificador=dict(capas=1,cabezas=4,dropout=0.))
        model=InformePropio(tok,cfg,16,usar_referencias=False).eval()
        x=dict(rostro_img=torch.randint(0,255,(2,16,3,96,96),dtype=torch.uint8),boca=torch.randint(0,255,(2,16,3,96,96),dtype=torch.uint8),
               audio_crudo=torch.randint(-10000,10000,(2,32000),dtype=torch.int16),
               ref_rostro_img=torch.zeros((2,3,96,96),dtype=torch.uint8),ref_voz_crudo=torch.zeros((2,48000),dtype=torch.int16))
        counts=dict(rostro=0,audio=0)
        def hook(name):
            def count(*unused):counts[name]+=1
            return count
        handles=[model.av.cnn_rostro.register_forward_hook(hook('rostro')),model.av.cnn_audio.register_forward_hook(hook('audio'))]
        with torch.no_grad():
            a=model.av(x)
            # Incluso si faltan los tensores de referencia, una ablación no debe leerlos.
            del x['ref_rostro_img'];del x['ref_voz_crudo']
            b=model.av(x)
        for handle in handles:handle.remove()
        self.assertEqual(counts,dict(rostro=2,audio=2))
        self.assertTrue(torch.equal(a[0],b[0]) and torch.equal(a[1],b[1]))
        self.assertEqual(tuple(a[1].shape),(2,4))


if __name__=='__main__':unittest.main()
