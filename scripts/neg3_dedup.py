#!/usr/bin/env python
"""neg3 valid 파일 vs D-Fire/FASDD/Places365 + neg3 내부 중복 검사. md5 정확 | dHash 해밍<=2 → 제외."""
import hashlib, numpy as np, pandas as pd
from pathlib import Path
from multiprocessing import Pool
from PIL import Image
EXT={'.jpg','.jpeg','.png','.webp','.bmp'}
REFS={'dfire':'data/DFire','fasdd':'data/FASDD','p365':'data/places365'}
NEAR=2; REPORT=4
def h(p):
    try:
        b=Path(p).read_bytes(); md5=hashlib.md5(b).hexdigest()
        a=np.asarray(Image.open(p).convert('L').resize((9,8),Image.LANCZOS),dtype=np.int16)
        bits=(a[:,1:]>a[:,:-1]).flatten()
        return (p,md5,int(np.packbits(bits).view('>u8')[0]))
    except Exception: return (p,None,None)
def popcnt(x):
    x=x-((x>>1)&0x5555555555555555); x=(x&0x3333333333333333)+((x>>2)&0x3333333333333333)
    x=(x+(x>>4))&0x0f0f0f0f0f0f0f0f; return ((x*0x0101010101010101)&0xffffffffffffffff)>>56
def hamming_hits(a,b,maxd):
    a=a.astype(np.uint64); b=b.astype(np.uint64); hits=[]
    for i in range(0,len(a),500):
        d=popcnt(a[i:i+500,None]^b[None,:]); ii,jj=np.nonzero(d<=maxd)
        hits+=[(i+x,y,int(d[x,y])) for x,y in zip(ii,jj)]
    return hits
if __name__=='__main__':
    out=Path('neg3/dedup'); out.mkdir(exist_ok=True)
    man=pd.read_csv('neg3/manifest_v2.csv'); v=man[man.valid].reset_index(drop=True)
    neg=[f'neg3/images/{f}' for f in v.filename]
    with Pool(20) as pool:
        ref={}
        for k,r in REFS.items():
            c=out/f'hash_{k}.parquet'
            if c.exists(): ref[k]=pd.read_parquet(c)
            else:
                fs=sorted(str(p) for p in Path(r).rglob('*') if p.suffix.lower() in EXT and p.is_file())
                print(k,'files',len(fs),flush=True)
                ref[k]=pd.DataFrame(pool.map(h,fs,chunksize=256),columns=['path','md5','dh']); ref[k].to_parquet(c)
        nt=pd.DataFrame(pool.map(h,neg,chunksize=64),columns=['path','md5','dh'])
    nt['filename']=v.filename; nt.to_parquet(out/'hash_neg3.parquet')
    ok=nt.dh.notna(); rows=[]
    for k,t in ref.items():
        t=t[t.md5.notna()]; m=nt[ok].merge(t,on='md5',suffixes=('','_ref'))
        rows+=[(r.filename,k,r.path_ref,'md5',0) for r in m.itertuples()]
        for i,j,d in hamming_hits(nt[ok].dh.values,t.dh.values,REPORT):
            rows.append((nt[ok].filename.iloc[i],k,t.path.iloc[j],'dhash',d))
    a=nt[ok].dh.values
    for i,j,d in hamming_hits(a,a,REPORT):
        if i<j: rows.append((nt[ok].filename.iloc[j],'neg3',nt[ok].filename.iloc[i],'dhash' if d else 'md5/dhash',d))
    rep=pd.DataFrame(rows,columns=['filename','ref_set','ref_path','kind','dist']).drop_duplicates()
    rep.to_csv(out/'dedup_report.csv',index=False)
    ex=rep[(rep.kind=='md5')|(rep.dist<=NEAR)].filename.unique()
    Path(out/'exclude.txt').write_text('\n'.join(sorted(ex))+'\n')
    print('\n[summary] neg3 valid',len(v),'| hash fail',(~ok).sum())
    print(rep.assign(lvl=np.where((rep.kind=='md5')|(rep.dist<=NEAR),'exclude','review')).groupby(['ref_set','lvl']).size().to_string())
    print('exclude files',len(ex))
    print(v[v.filename.isin(ex)].type.value_counts().to_string())
