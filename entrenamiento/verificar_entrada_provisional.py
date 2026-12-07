"""Comprueba video, referencias y tensores reales sin emitir un diagnóstico de autenticidad."""
import csv,importlib,json
from pathlib import Path
import cv2,numpy as np,torch
from comun import Rostros,imagenes_de_video,audio_de_video,leer_wav,ajustar_largo
from modelo import InformePropio,TokenizadorPropio

if __name__=='__main__':
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(42)
    project=Path(__file__).resolve().parents[1];collection=project/'recopilacion';dest=collection/'data/preparacion_75'
    with (dest/'manifiesto_provisional.csv').open(encoding='utf-8-sig',newline='') as f:
        row=next(r for r in csv.DictReader(f,delimiter=';') if r['procedencia']=='recopilacion_provisional')
    prep=importlib.import_module('03_preparar_entradas');detector=Rostros(collection/'data/modelos')
    video=collection/row['archivo'];frames=imagenes_de_video(video,16,2.)
    result=prep.recortes_clip(frames,detector,16,96)
    if result is None:raise ValueError('La muestra de prueba no produjo recortes; revisar la fuente')
    faces,mouths,valid=result;pid=row['persona_id_candidata'];folder=collection/'data/referencias'/pid
    image=cv2.imread(str(folder/'ref_1.jpg'));face=detector.principal(image)
    if face is None:raise ValueError('No se pudo preparar la foto de referencia')
    photo=detector.recortes(image,face,tam_rostro=96,tam_boca=96)[0]
    x=dict(rostro_img=prep.a_tensor_img(faces),boca=prep.a_tensor_img(mouths),
        audio_crudo=prep.a_int16(ajustar_largo(audio_de_video(video,16000),32000)),
        ref_rostro_img=prep.a_tensor_img(photo),ref_voz_crudo=prep.a_int16(ajustar_largo(leer_wav(folder/'voz.wav'),48000)))
    expected=dict(rostro_img=(16,3,96,96),boca=(16,3,96,96),audio_crudo=(32000,),ref_rostro_img=(3,96,96),ref_voz_crudo=(48000,))
    assert all(tuple(x[k].shape)==shape for k,shape in expected.items())
    tok=TokenizadorPropio.construir(['Comprobación técnica sin diagnóstico.'])
    config=dict(dim=64,capas_temporales=1,cabezas=4,dropout=0.,max_tokens_informe=32,decodificador=dict(capas=1,cabezas=4,dropout=0.))
    model=InformePropio(tok,config,16).eval()
    with torch.no_grad():tokens,logits=model.av({k:v.unsqueeze(0) for k,v in x.items()})
    assert tokens.shape==(1,18,64) and logits.shape==(1,4) and torch.isfinite(tokens).all() and torch.isfinite(logits).all()
    output=dest/'prueba_entrada_real';output.mkdir(exist_ok=True)
    torch.save(dict(**x,rostro_valido=torch.from_numpy(valid)),output/'entrada_sin_etiqueta.pt')
    panels=[cv2.resize(frames[0],(192,128)),cv2.resize(faces[0],(192,128)),cv2.resize(mouths[0],(192,128)),cv2.resize(photo,(192,128))]
    strip=np.hstack(panels);canvas=np.full((175,768,3),245,np.uint8);canvas[32:160]=strip
    for i,title in enumerate(['Video candidato','Recorte rostro','Recorte boca','Referencia pendiente']):cv2.putText(canvas,title,(i*192+5,22),cv2.FONT_HERSHEY_SIMPLEX,.42,(20,20,20),1,cv2.LINE_AA)
    cv2.imwrite(str(output/'entradas_modelo.jpg'),canvas)
    summary=dict(clip_id=row['clip_id'],persona_id_candidata=pid,identidad_confirmada=False,etiqueta_autenticidad='pendiente',
        imagenes_con_rostro_detectado=int(valid.sum()),imagenes=16,tensores={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in x.items()},
        tokens_audiovisuales=list(tokens.shape),salidas_auxiliares=list(logits.shape),valores_finitos=True,modelo_entrenado=False,diagnostico_emitido=False,
        limite='Solo prueba de lectura, preprocesamiento y paso por una red pequeña sin entrenar; no valida identidad ni autenticidad.')
    (dest/'prueba_entrada_real.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
