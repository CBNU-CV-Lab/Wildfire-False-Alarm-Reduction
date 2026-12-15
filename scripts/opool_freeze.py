#!/usr/bin/env python
"""출처 교체 재현 리스트 동결(Open Images V7 val). candidates.csv 순서에서 다운로드 실패·육안 제외(opool/exclude_fire.txt)를 뺀 뒤
  앞 1,000장 = o1000, 그 앞 100장 = o100(⊂ o1000), o100 을 10회 반복한 심링크 사본 1,000개 = rep100x10.
산출(새 파일만): data/lists/o100.txt, o1000.txt(+md5), opool/rep100x10/images/*, data/lists/dfire_{nOc1000,nOr100x10}_g2_train.txt, data/dfire_<tag>_g2.yaml"""
import hashlib, os, pandas as pd
R = os.path.abspath('opool'); L = 'data/lists'; md5 = lambda xs: hashlib.md5(''.join(x + '\n' for x in xs).encode()).hexdigest()
ix = pd.read_csv('opool/review/index.csv').set_index('idx'); ex = pd.read_csv('opool/review/exclude_idx.tsv', sep='\t', header=None, names=['idx', 'reason'])
ex['file_name'] = ex.idx.map(ix.image_file); ex['top'] = ex.idx.map(ix.top); ex['n'] = ex.idx.map(ix.n)
assert not os.path.exists('opool/exclude_fire.txt')
with open('opool/exclude_fire.txt', 'x') as f:
    f.write('# 출처 교체 재현 육안 제외 (10/6, Claude 가 review sheet 7장 168항목 전수 확인). 열: file_name<TAB>idx<TAB>max conf<TAB>발화 모델 수<TAB>사유\n')
    for r in ex.itertuples(): f.write(f'{r.file_name}\t{r.idx}\t{r.top:.2f}\t{int(r.n)}\t{r.reason}\n')
c = pd.read_csv('opool/candidates.csv'); v = c[c.ok & ~c.file_name.isin(set(ex.file_name))].sort_values('order')
assert len(v) >= 1000; o1000 = [f'{R}/images/{f}' for f in v.file_name[:1000]]; o100 = o1000[:100]
tr = [l.strip() for l in open(f'{L}/dfire_g2_train.txt') if l.strip()]; assert len(tr) == 13776
REP = f'{R}/rep100x10/images'; rep = [f'{REP}/r{k}_{os.path.basename(p)}' for k in range(10) for p in o100]
new = [f'{L}/o100.txt', f'{L}/o1000.txt', REP] + [f'{L}/dfire_{t}_g2_train.txt' for t in ('nOc1000', 'nOr100x10')] + [f'data/dfire_{t}_g2.yaml' for t in ('nOc1000', 'nOr100x10')]
assert not any(os.path.exists(p) for p in new), [p for p in new if os.path.exists(p)]
for k, xs in (('o100', o100), ('o1000', o1000)):
    open(f'{L}/{k}.txt', 'x').write(''.join(x + '\n' for x in xs)); open(f'{L}/{k}.txt.md5', 'x').write(f'{md5(xs)}  {k}.txt\n'); print(k, len(xs), md5(xs)[:8])
os.makedirs(REP)
for k in range(10):
    for p in o100: os.symlink(p, f'{REP}/r{k}_{os.path.basename(p)}')
ref = open('data/dfire_n3c1000_g2.yaml').read()
for t, xs in (('nOc1000', o1000), ('nOr100x10', rep)):
    open(f'{L}/dfire_{t}_g2_train.txt', 'x').write(''.join(x + '\n' for x in tr + xs)); y = ref.replace('dfire_n3c1000_g2_train.txt', f'dfire_{t}_g2_train.txt'); assert t in y; open(f'data/dfire_{t}_g2.yaml', 'x').write(y)
    print(f'train {t} = 13776 + {len(xs)}  md5(neg) {md5(xs)[:8]}')
print('excluded', len(ex), '| valid', len(v))
