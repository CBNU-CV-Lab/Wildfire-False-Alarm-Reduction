#!/usr/bin/env python
"""일반 풀(G pool) 수집 — 문서 43 §A (10/2 승인). COCO train2017 에서 불·연기 캡션 이미지를 제외한 뒤 무작위(seed 42) N 장을 받는다.
  1) annotations_trainval2017.zip → captions_train2017.json 만 추출
  2) 캡션 5개 중 하나라도 KW 정규식에 걸리면 제외 → 남은 것에서 seed 42 로 N 장 추출(순서 고정)
  3) coco_url 로 내려받아 gpool/images/coco_<file_name> 저장, PIL 끝까지 디코드 확인
산출: gpool/candidates.csv(추출 순서 그대로: order,image_id,file_name,width,height,ok), gpool/caption_excluded.csv, gpool/fetch_log.json
기존 파일은 덮어쓰지 않는다(이미 받은 이미지는 skip). 학습 리스트·프로브 분할은 gpool_freeze.py 에서 한다."""
import argparse, io, json, os, re, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=15600); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--workers', type=int, default=32); A = ap.parse_args()
ROOT = 'gpool'; os.makedirs(f'{ROOT}/images', exist_ok=True)
ZIP = f'{ROOT}/annotations_trainval2017.zip'; CAP = f'{ROOT}/captions_train2017.json'
KW = re.compile(r'\b(fire|fires|fired|flame|flames|flaming|blaze|blazing|smoke|smokes|smoking|smoky|smokey|smoked|candle|candles|candlelight|fireplace|bonfire|campfire|burn|burns|burning|burnt|burned|torch|torches|lighter|cigarette|cigarettes|cigar|cigars|fireworks|firework|lava|volcano|explosion|exhaust|chimney|incense|ember|embers|ashes|wildfire|grilling|barbecue|barbeque|bbq|flambe|welding|sparks|sparkler|sparklers|lantern|lanterns)\b', re.I)
if not os.path.exists(CAP):
    if not os.path.exists(ZIP):
        print('download annotations ...', flush=True); urllib.request.urlretrieve('http://images.cocodataset.org/annotations/annotations_trainval2017.zip', ZIP)
    with zipfile.ZipFile(ZIP) as z, open(CAP, 'wb') as f: f.write(z.read('annotations/captions_train2017.json'))
J = json.load(open(CAP)); imgs = pd.DataFrame(J['images'])[['id', 'file_name', 'coco_url', 'width', 'height']].rename(columns={'id': 'image_id'})
caps = pd.DataFrame(J['annotations'])[['image_id', 'caption']]; caps['hit'] = caps.caption.map(lambda s: bool(KW.search(s)))
bad = set(caps[caps.hit].image_id); print(f'COCO train2017 images {len(imgs)} | caption-excluded {len(bad)} ({len(bad)/len(imgs)*100:.1f}%)', flush=True)
if not os.path.exists(f'{ROOT}/caption_excluded.csv'):
    caps[caps.hit].merge(imgs[['image_id', 'file_name']]).to_csv(f'{ROOT}/caption_excluded.csv', index=False)
pool = imgs[~imgs.image_id.isin(bad)].sort_values('image_id').reset_index(drop=True)
sel = pool.sample(A.n, random_state=A.seed).reset_index(drop=True); sel.insert(0, 'order', range(len(sel)))
def get(r):
    dst = f'{ROOT}/images/coco_{r.file_name}'
    for k in range(4):
        try:
            if not os.path.exists(dst):
                data = urllib.request.urlopen(r.coco_url, timeout=60).read(); Image.open(io.BytesIO(data)).load()
                with open(dst + '.part', 'wb') as f: f.write(data)
                os.replace(dst + '.part', dst)
            else:
                with Image.open(dst) as im: im.load()
            return True
        except Exception as e:
            err = repr(e)[:100]; time.sleep(2 * (k + 1))
    print('FAIL', r.file_name, err, flush=True); return False
t0 = time.time()
with ThreadPoolExecutor(A.workers) as ex: ok = list(ex.map(get, sel.itertuples()))
sel['ok'] = ok; sel.drop(columns=['coco_url']).to_csv(f'{ROOT}/candidates.csv', index=False)
json.dump(dict(date=time.strftime('%F %T'), source='COCO train2017 (images.cocodataset.org)', n_total=len(imgs), n_caption_excluded=len(bad), n_requested=A.n, n_ok=int(sum(ok)), seed=A.seed, kw=KW.pattern, sec=round(time.time() - t0)), open(f'{ROOT}/fetch_log.json', 'w'), indent=1, ensure_ascii=False)
print(f'downloaded ok {sum(ok)}/{A.n} in {time.time()-t0:.0f}s -> {ROOT}/candidates.csv', flush=True)
