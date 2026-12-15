#!/usr/bin/env python
"""Fire R1 E7(문서 93 §7): HARD(G)/RAND(G) 후보군 기록만 만든다. 결과(IAR·FAR)는 계산하지 않는다.
사용: python scripts/r1_e7_manifest.py  → runs/analysis_r1/e7/E7_pool_manifest.csv"""
import pandas as pd, hashlib, json, os
L = 'data/lists/'; os.makedirs('runs/analysis_r1/e7', exist_ok=True)
nm = lambda x: x.strip().rsplit('/', 1)[-1].replace('coco_', '')
r = lambda f: [nm(l) for l in open(L + f) if l.strip()]
md = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()[:8]
m = pd.read_csv('gpool/manifest_frozen.csv'); pool = set(m[m.role == 'pool'].file_name); spare = set(m[m.role == 'spare'].file_name)
fl = json.load(open('gpool/fetch_log.json'))
rows = [dict(pool_id='COCO_cand15600', role='후보 추출', n=fl.get('n_requested'), criteria='COCO train2017에서 불·연기 캡션(정규식) 제외 후 무작위 추출', order_seed='pandas sample random_state=42 (gpool_fetch.py)', parent='COCO train2017', list_file='gpool/candidates.csv', md5=md('gpool/candidates.csv'), note=f"n_ok={fl.get('n_ok')}; 육안 불 제외 {int((m.role == 'excluded_fire').sum())}"),
        dict(pool_id='G_probe3000', role='평가 전용', n=int((m.role == 'probe').sum()), criteria='후보 추출 순서 앞 3,000', order_seed='추출 순서', parent='COCO_cand15600', list_file='probe_G_coco3000.txt', md5=md(L + 'probe_G_coco3000.txt'), note='학습에 쓰지 않음'),
        dict(pool_id='G_pool10000(RAND pool)', role='학습 풀', n=len(pool), criteria='후보 추출 순서 다음 10,000', order_seed='추출 순서', parent='COCO_cand15600', list_file='g10000.txt', md5=md(L + 'g10000.txt'), note='RAND 표본 4개 모두 여기서 뽑음'),
        dict(pool_id='G_spare2560', role='예비', n=len(spare), criteria='후보 추출 순서 나머지', order_seed='추출 순서', parent='COCO_cand15600', list_file='gpool/manifest_frozen.csv(role=spare)', md5='', note=''),
        dict(pool_id='HARD_cand12560', role='HARD 후보', n=len(pool | spare), criteria='G_pool10000 + G_spare2560 (w51_select.py)', order_seed='-', parent='COCO_cand15600', list_file='-', md5='', note='RAND pool(10,000)은 이 집합의 부분집합')]
for k, f, how, sd in [('RAND G1000', 'g1000.txt', 'g10000[:1000] (앞부분)', '추출 순서'), ('RAND rA', 'g1000_rA.txt', 'g10000[1000:]의 순열 [0:1000]', 'RandomState(261020)'),
                      ('RAND rB', 'g1000_rB.txt', '같은 순열 [1000:2000]', 'RandomState(261020)'), ('RAND rC', 'g1000_rC.txt', '같은 순열 [2000:3000]', 'RandomState(261020)')]:
    s = set(r(f)); rows.append(dict(pool_id=k, role='RAND 표본', n=len(s), criteria=how, order_seed=sd, parent='G_pool10000', list_file=f, md5=md(L + f), note=f'풀 {len(s & pool)} / 예비 {len(s & spare)}'))
for d in ('waam', 'v8n'):
    for sd in range(3, 8):
        f = f'w51_ghard_{d}_s{sd}.txt'; s = set(r(f))
        rows.append(dict(pool_id=f'HARD {d} s{sd}', role='HARD 표본', n=len(s), criteria='HARD_cand12560에서 h(그 seed Base의 conf 0.01 추론 최대 conf) 상위 1,000, 동률 파일명순', order_seed='-', parent='HARD_cand12560', list_file=f, md5=md(L + f), note=f'풀 {len(s & pool)} / 예비 {len(s & spare)}'))
D = pd.DataFrame(rows); D.to_csv('runs/analysis_r1/e7/E7_pool_manifest.csv', index=False); print(D[['pool_id', 'n', 'parent', 'note']].to_string(index=False))
