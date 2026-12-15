#!/usr/bin/env python
"""일반 풀 동결 — 문서 43 §A-4·§B. gpool/candidates.csv(추출 순서) 에서 내려받기 실패·육안 제외(gpool/exclude_fire.txt)를 뺀 뒤
  앞 3,000장 = G-프로브(평가 전용) / 다음 10,000장 = 학습 풀(g100 ⊂ g1000 ⊂ g3600 ⊂ g10000 prefix 중첩) / 나머지 = 예비.
  verifier 분할: g10000 앞 8,000 = vtrain, 뒤 2,000 = vval.
산출(전부 새 파일 — 하나라도 있으면 중단, 덮어쓰기 없음):
  data/lists/probe_G_coco3000.txt, g100.txt, g1000.txt, g3600.txt, g10000.txt, g10000_vtrain.txt, g10000_vval.txt (+ 각 .md5)
  data/gprobe3000/ , data/gpool_g10000/  (eval_harness --dataset places365 --places-dir 용 심링크 디렉터리)
  gpool/rep100x10/images/r<k>_<파일>  (g100 을 10회 반복한 심링크 사본 1,000개; 라벨 없음 = background)
  data/lists/dfire_{nGc1000,nGr100x10,nGc3600,nGc10000}_g2_train.txt + data/dfire_<tag>_g2.yaml
  gpool/manifest_frozen.csv (order,file_name,role)
사용: python scripts/gpool_freeze.py [--dry]"""
import argparse, hashlib, os, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--dry', action='store_true'); A = ap.parse_args()
ROOT = os.path.abspath('gpool'); IMG = f'{ROOT}/images'; L = 'data/lists'
c = pd.read_csv('gpool/candidates.csv'); ex = set()
if os.path.exists('gpool/exclude_fire.txt'):
    ex = set(l.split('\t')[0].strip() for l in open('gpool/exclude_fire.txt') if l.strip() and not l.startswith('#'))
c['excluded'] = c.file_name.isin(ex); assert ex <= set(c.file_name), '제외 목록에 후보 밖 파일명'
v = c[c.ok & ~c.excluded].sort_values('order').reset_index(drop=True)
assert all(os.path.exists(f'{IMG}/coco_{f}') for f in v.file_name)
print(f'candidates {len(c)} | download fail {int((~c.ok).sum())} | visual-excluded {int(c.excluded.sum())} | valid {len(v)}')
assert len(v) >= 13000, '유효 장수 부족'
P = lambda fs: [f'{IMG}/coco_{f}' for f in fs]
probe, pool = v.file_name[:3000].tolist(), v.file_name[3000:13000].tolist()
S = {'probe_G_coco3000': P(probe), 'g100': P(pool[:100]), 'g1000': P(pool[:1000]), 'g3600': P(pool[:3600]), 'g10000': P(pool), 'g10000_vtrain': P(pool[:8000]), 'g10000_vval': P(pool[8000:])}
assert not set(probe) & set(pool) and len(set(pool)) == 10000 and len(set(probe)) == 3000
tr = [l.strip() for l in open(f'{L}/dfire_g2_train.txt') if l.strip()]; assert len(tr) == 13776
REP = f'{ROOT}/rep100x10/images'; rep = [f'{REP}/r{k}_coco_{f}' for k in range(10) for f in pool[:100]]
ARMS = {'nGc1000': S['g1000'], 'nGr100x10': rep, 'nGc3600': S['g3600'], 'nGc10000': S['g10000']}
md5 = lambda xs: hashlib.md5(''.join(x + '\n' for x in xs).encode()).hexdigest()
for k, xs in S.items(): print(f'{k:18s} n={len(xs):5d} md5={md5(xs)[:8]}')
for k, xs in ARMS.items(): print(f'train {k:10s} = 13776 + {len(xs)} = {13776+len(xs)}')
if A.dry: raise SystemExit
new = [f'{L}/{k}.txt' for k in S] + [f'{L}/dfire_{k}_g2_train.txt' for k in ARMS] + [f'data/dfire_{k}_g2.yaml' for k in ARMS] + ['data/gprobe3000', 'data/gpool_g10000', f'{ROOT}/rep100x10', 'gpool/manifest_frozen.csv']
assert not any(os.path.exists(p) for p in new), f'이미 있음: {[p for p in new if os.path.exists(p)]}'
for k, xs in S.items():
    open(f'{L}/{k}.txt', 'x').write(''.join(x + '\n' for x in xs)); open(f'{L}/{k}.txt.md5', 'x').write(f'{md5(xs)}  {k}.txt\n')
for d, xs in (('data/gprobe3000', S['probe_G_coco3000']), ('data/gpool_g10000', S['g10000'])):
    os.makedirs(d)
    for x in xs: os.symlink(x, f'{d}/{os.path.basename(x)}')
os.makedirs(REP)
for k in range(10):
    for f in pool[:100]: os.symlink(f'{IMG}/coco_{f}', f'{REP}/r{k}_coco_{f}')
ref = open('data/dfire_n3c1000_g2.yaml').read()
for k, xs in ARMS.items():
    open(f'{L}/dfire_{k}_g2_train.txt', 'x').write(''.join(x + '\n' for x in tr + xs))
    y = ref.replace('dfire_n3c1000_g2_train.txt', f'dfire_{k}_g2_train.txt'); assert k in y; open(f'data/dfire_{k}_g2.yaml', 'x').write(y)
role = {f: 'probe' for f in probe}; role.update({f: 'pool' for f in pool})
c['role'] = c.file_name.map(role).fillna(''); c.loc[c.excluded, 'role'] = 'excluded_fire'; c.loc[~c.ok, 'role'] = 'download_fail'; c.loc[c.role == '', 'role'] = 'spare'
c['pool_rank'] = c.file_name.map({f: i for i, f in enumerate(pool)})
c.to_csv('gpool/manifest_frozen.csv', index=False); print(c.role.value_counts().to_dict(), '-> lists, yaml, symlink dirs, gpool/manifest_frozen.csv')
