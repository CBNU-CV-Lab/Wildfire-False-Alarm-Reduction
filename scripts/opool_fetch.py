#!/usr/bin/env python
"""출처 교체 재현용 일반 풀(O pool) 수집 — Open Images V7 validation split(사람 검증 이미지 수준 라벨).
  1) 라벨: 사람이 '있음'(Confidence=1)으로 검증한 클래스 중 이름이 불·연기 KW(문서 43 §A-2 COCO 캡션 정규식과 같은 것)에 걸리는 이미지 제외
  2) 남은 이미지에서 seed 42 로 N 장을 순서 고정 추출 → https://s3.amazonaws.com/open-images-dataset/validation/<id>.jpg 다운로드, PIL 끝까지 디코드
산출(opool/): candidates.csv(order,image_id,file_name,ok), label_excluded.csv, fetch_log.json, images/oi_<id>.jpg. 이미 받은 파일은 skip, 덮어쓰기 없음."""
import argparse, io, json, os, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1600); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--workers', type=int, default=24); A = ap.parse_args()
R = 'opool'; os.makedirs(f'{R}/images', exist_ok=True)
U = {'cls': 'https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv', 'lab': 'https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv'}
for k, u in U.items():
    f = f'{R}/{os.path.basename(u)}'
    if not os.path.exists(f): print('download', u, flush=True); urllib.request.urlretrieve(u, f)
KW = re.compile(r'\b(fire|fires|fired|flame|flames|flaming|blaze|blazing|smoke|smokes|smoking|smoky|smokey|smoked|candle|candles|candlelight|fireplace|bonfire|campfire|burn|burns|burning|burnt|burned|torch|torches|lighter|cigarette|cigarettes|cigar|cigars|fireworks|firework|lava|volcano|explosion|exhaust|chimney|incense|ember|embers|ashes|wildfire|grilling|barbecue|barbeque|bbq|flambe|welding|sparks|sparkler|sparklers|lantern|lanterns)\b', re.I)
cls = pd.read_csv(f'{R}/oidv7-class-descriptions.csv'); cls.columns = ['LabelName', 'DisplayName']
lab = pd.read_csv(f'{R}/oidv7-val-annotations-human-imagelabels.csv')
fire_cls = cls[cls.DisplayName.astype(str).map(lambda s: bool(KW.search(s)))]
pos = lab[lab.Confidence == 1]
bad = pos[pos.LabelName.isin(fire_cls.LabelName)].merge(fire_cls)
all_ids = sorted(lab.ImageID.unique()); bad_ids = set(bad.ImageID)
print(f'OI V7 val images(with human labels) {len(all_ids)} | fire-KW classes {len(fire_cls)}: {sorted(fire_cls.DisplayName)[:30]} | excluded {len(bad_ids)}', flush=True)
if not os.path.exists(f'{R}/label_excluded.csv'): bad[['ImageID', 'DisplayName']].to_csv(f'{R}/label_excluded.csv', index=False)
pool = pd.DataFrame({'image_id': [i for i in all_ids if i not in bad_ids]})
sel = pool.sample(A.n, random_state=A.seed).reset_index(drop=True); sel.insert(0, 'order', range(len(sel))); sel['file_name'] = 'oi_' + sel.image_id + '.jpg'
def get(r):
    dst = f'{R}/images/{r.file_name}'
    for k in range(4):
        try:
            if not os.path.exists(dst):
                data = urllib.request.urlopen(f'https://s3.amazonaws.com/open-images-dataset/validation/{r.image_id}.jpg', timeout=60).read(); Image.open(io.BytesIO(data)).load()
                open(dst + '.part', 'wb').write(data); os.replace(dst + '.part', dst)
            else:
                with Image.open(dst) as im: im.load()
            return True
        except Exception as e:
            err = repr(e)[:100]; time.sleep(2 * (k + 1))
    print('FAIL', r.file_name, err, flush=True); return False
t0 = time.time()
with ThreadPoolExecutor(A.workers) as ex: sel['ok'] = list(ex.map(get, sel.itertuples()))
sel.to_csv(f'{R}/candidates.csv', index=False)
json.dump(dict(date=time.strftime('%F %T'), source='Open Images V7 validation (human-verified image labels), s3 open-images-dataset', n_labeled=len(all_ids), n_fire_classes=len(fire_cls), fire_classes=sorted(fire_cls.DisplayName), n_label_excluded=len(bad_ids), n_requested=A.n, n_ok=int(sel.ok.sum()), seed=A.seed, kw=KW.pattern, sec=round(time.time() - t0)), open(f'{R}/fetch_log.json', 'w'), indent=1, ensure_ascii=False)
print(f'downloaded ok {int(sel.ok.sum())}/{A.n} in {time.time()-t0:.0f}s', flush=True)
