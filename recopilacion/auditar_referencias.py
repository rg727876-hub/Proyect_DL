"""Controles técnicos de referencias. No certifica identidad ni autenticidad."""
import csv,json,wave
from pathlib import Path
import cv2,numpy as np
from filtrar import cargar_detector,cargar_vad,mascara_habla
ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
DEST=DATA/"revision_referencias"

def leer(path):
    if not path.exists():return []
    text=path.read_text(encoding="utf-8-sig")
    sep=";" if text.splitlines()[0].count(";")>text.splitlines()[0].count(",") else ","
    return list(csv.DictReader(text.splitlines(),delimiter=sep))

if __name__=="__main__":
    cv2.setNumThreads(2)
    DEST.mkdir(parents=True,exist_ok=True)
    detector=cargar_detector();vad=cargar_vad()
    meta={r["persona_id"]:r for r in leer(DATA/"videos_referencia.csv")}
    contrasts=DEST/'contrastes.json'
    contrasts={r['persona_id']:r for r in json.loads(contrasts.read_text(encoding='utf-8'))} if contrasts.exists() else {}
    resultados=[];centroides={}
    for person in leer(ROOT/"personas.csv"):
        pid=person["persona_id"];folder=DATA/"referencias"/pid
        photos=sorted(folder.glob("ref_*.jpg"));emb=[];fallos=[];boxes=[]
        for path in photos:
            image=cv2.imread(str(path))
            if image is None:fallos.append(path.name+":ilegible");continue
            image=detector.reducir(image)
            faces=detector.detectar(image)
            h,w=image.shape[:2]
            faces=[f for f in faces if f[2]*f[3]>=.02*h*w]
            if len(faces)!=1:fallos.append(path.name+":rostros="+str(len(faces)))
            if faces:
                face=max(faces,key=lambda f:f[2]*f[3]);emb.append(detector.embedding(image,face))
                boxes.append((path,image,face))
        similarity=min((float(np.dot(a,b)) for i,a in enumerate(emb) for b in emb[i+1:]),default=None)
        wav=folder/"voz.wav";duration=rms=clipped=speech=None
        if wav.exists():
            try:
                with wave.open(str(wav),"rb") as f:
                    rate=f.getframerate();channels=f.getnchannels();width=f.getsampwidth()
                    signal=np.frombuffer(f.readframes(f.getnframes()),dtype=np.int16).astype(float)/32768
                    duration=f.getnframes()/rate
                rms=float(np.sqrt(np.mean(signal**2)));clipped=float(np.mean(np.abs(signal)>.99))
                if rate==16000 and channels==1 and width==2:speech=float(mascara_habla(wav,vad).mean())
                else:fallos.append("Formato voz distinto de mono16k16bit")
            except Exception as exc:fallos.append("audio:"+str(exc))
        if len(photos)<3:fallos.append("Menos de tres fotos")
        if not wav.exists():fallos.append("Falta voz")
        if duration is not None and duration<2.9:fallos.append("Referencia vocal corta")
        if rms is not None and rms<.005:fallos.append("Audio de volumen bajo")
        if clipped is not None and clipped>.01:fallos.append("Más de 1% de muestras de audio cerca de saturación")
        if similarity is not None and similarity<.363:fallos.append("Fotos de referencia inconsistentes según SFace")
        if speech is not None and speech<.8:fallos.append("Menos de 80% habla según VAD")
        # Una marca antigua no demuestra que la causa siga presente en los archivos actuales.
        apoyo=int(meta.get(pid,{}).get('videos_con_apoyo') or 0)
        if apoyo==0:fallos.append('Sin recurrencia visual registrada en otras grabaciones')
        if contrasts.get(pid,{}).get('resultado')=='no_concluyente':fallos.append(contrasts[pid]['observacion'])
        if len(emb)==3:
            mean=np.mean(emb,axis=0);centroides[pid]=mean/(np.linalg.norm(mean)+1e-9)
        row=dict(persona_id=pid,nombre=person["nombre"],fotos=len(photos),segundos_voz=round(duration,3) if duration is not None else "",rms=round(rms,5) if rms is not None else "",fraccion_habla=round(speech,3) if speech is not None else "",coseno_min_fotos=round(similarity,3) if similarity is not None else "",observaciones=" | ".join(fallos),estado="pendiente_revision_humana" if photos and wav.exists() else "referencia_incompleta",identidad_confirmada="no",voz_confirmada="no",video_fuente=meta.get(pid,{}).get("video_id",""),voz_desde_segundos=meta.get(pid,{}).get("voz_inicio_s",""),notas_extraccion=meta.get(pid,{}).get("notas",""))
        if len(emb)<3 or duration is None or duration<2.9 or any('Formato voz' in f or f.startswith('audio:') for f in fallos):
            row['estado']='referencia_incompleta'
        resultados.append(row)
        row['fraccion_saturacion_audio'] = round(clipped,5) if clipped is not None else ''
        row['marca_manual_historica']=meta.get(pid,{}).get('verificar_manual')=='1'
        row['apoyo_visual_registrado']=apoyo
        row['referencias_similares_actuales']=''
        row['fuente_adicional_contraste']=contrasts.get(pid,{}).get('fuente_adicional','')
    # Comparar exactamente las tres fotos guardadas que usa el pipeline,
    # sin mezclar centroides de extracciones anteriores con archivos actuales.
    pairs=[];by_id={r['persona_id']:r for r in resultados};ids=sorted(centroides)
    for i,pid in enumerate(ids):
        for other in ids[i+1:]:
            value=float(np.dot(centroides[pid],centroides[other]))
            if value<.363:continue
            pairs.append(dict(archivo_a=pid,archivo_b=other,coseno=round(value,4)))
            for a,b in [(pid,other),(other,pid)]:
                r=by_id[a]
                text=f'{b} (cos {value:.3f})'
                r['referencias_similares_actuales']+='; '+text if r['referencias_similares_actuales'] else text
    for row in resultados:
        if row['referencias_similares_actuales']:
            row['observaciones']+=(' | ' if row['observaciones'] else '')+'Similitud entre archivos de referencia: '+row['referencias_similares_actuales']
        row['marca_historica_sin_causa_actual']=row['marca_manual_historica'] and not row['observaciones']
        print(row['persona_id'],row['estado'],row['observaciones'],flush=True)
    (DEST/'similitudes_actuales.json').write_text(json.dumps(dict(umbral=.363,advertencia='Similitud técnica entre archivos; no confirma identidad ni que dos personas sean la misma.',comparaciones=pairs),ensure_ascii=False,indent=2),encoding='utf-8')
    with (DEST/"revision_tecnica.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(resultados[0]),delimiter=";");w.writeheader();w.writerows(resultados)
    (DEST/"resumen.json").write_text(json.dumps(resultados,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Revisión técnica guardada; no se ha certificado ninguna identidad o voz.",flush=True)
