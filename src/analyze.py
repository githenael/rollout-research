import sys, glob, os, json
import numpy as np, librosa, soundfile as sf, pyloudnorm as pyln
KEYS=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
maj=np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88]); mnr=np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
def key(chroma):
    c=chroma.mean(1); best=None
    for i in range(12):
        for nm,p in (('maj',maj),('min',mnr)):
            r=np.corrcoef(c,np.roll(p,i))[0,1]
            if best is None or r>best[0]: best=(r,f"{KEYS[i]} {nm}")
    return best[1], round(float(best[0]),2)
rows=[]
for f in sorted(glob.glob(sys.argv[1]+'/*.wav')):
    data,sr=sf.read(f); mono=data.mean(1) if data.ndim>1 else data
    lufs=pyln.Meter(sr).integrated_loudness(data)
    peak=20*np.log10(np.max(np.abs(data))+1e-9)
    y=librosa.resample(mono.astype(np.float32),orig_sr=sr,target_sr=22050); s=22050
    tempo,_=librosa.beat.beat_track(y=y,sr=s); tempo=float(np.atleast_1d(tempo)[0])
    ch=librosa.feature.chroma_cqt(y=y,sr=s); k,conf=key(ch)
    cent=float(librosa.feature.spectral_centroid(y=y,sr=s).mean())
    S=np.abs(librosa.stft(y))**2; fr=librosa.fft_frequencies(sr=s)
    low=S[fr<150].sum()/S.sum()
    rms=librosa.feature.rms(y=y)[0]; dr=20*np.log10(np.percentile(rms,95)/(np.percentile(rms,10)+1e-9))
    onset=float(librosa.onset.onset_strength(y=y,sr=s).mean())
    rows.append(dict(track=os.path.basename(f),dur_s=round(len(mono)/sr),bpm=round(tempo,1),key=k,key_conf=conf,lufs=round(lufs,1),peak_dbfs=round(peak,1),centroid_hz=round(cent),low_end_pct=round(100*low,1),dyn_range_db=round(float(dr),1),onset=round(onset,2)))
import pandas as pd; df=pd.DataFrame(rows); print(df.to_string(index=False)); df.to_csv('features.csv',index=False)
