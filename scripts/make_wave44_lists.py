#!/usr/bin/env python
"""문서 44(계획변경, 10/4) wave 리스트: 모두 동결 리스트에서 파생(새 이미지 없음, 육안 확인 불필요).
  G250 / G500      = g10000 prefix 250 / 500 (g100 ⊂ g250 ⊂ g500 ⊂ g1000 중첩)            tag nGc250 / nGc500
  G10x100          = g10000 prefix 10 을 100회 반복(심링크 사본 1,000개, gpool/rep10x100)       tag nGr10x100
  S3600+G3600      = hn3600(md5 32b853f6) + g3600(md5 380050c1) = 7,200장                   tag n3cG3600
  verifier 부분집합 = g10000_vtrain 의 [3600:8000] (G3600 detector 학습에 안 쓰인 4,400장)      data/lists/g_vtrain_3600to8000.txt
산출(새 파일만, 있으면 중단): data/lists/g250.txt g500.txt g10.txt(+md5), gpool/rep10x100/images/*, data/lists/dfire_{nGc250,nGc500,nGr10x100,n3cG3600}_g2_train.txt, data/dfire_<tag>_g2.yaml"""
import hashlib, os
L = 'data/lists'; md5 = lambda xs: hashlib.md5(''.join(x + '\n' for x in xs).encode()).hexdigest()
g = [l.strip() for l in open(f'{L}/g10000.txt') if l.strip()]; assert len(g) == 10000 and md5(g).startswith('2e2d0516')
hn = [l.strip() for l in open(f'{L}/hn3600.txt') if l.strip()]; assert len(hn) == 3600 and md5(hn).startswith('32b853f6')
tr = [l.strip() for l in open(f'{L}/dfire_g2_train.txt') if l.strip()]; assert len(tr) == 13776
g1000 = [l.strip() for l in open(f'{L}/g1000.txt') if l.strip()]; assert g[:1000] == g1000
REP = os.path.abspath('gpool/rep10x100/images'); rep = [f'{REP}/r{k:03d}_{os.path.basename(p)}' for k in range(100) for p in g[:10]]
S = {'g10': g[:10], 'g250': g[:250], 'g500': g[:500], 'g_vtrain_3600to8000': g[3600:8000]}
ARMS = {'nGc250': g[:250], 'nGc500': g[:500], 'nGr10x100': rep, 'n3cG3600': hn + g[:3600]}
new = [f'{L}/{k}.txt' for k in S] + [f'{L}/dfire_{k}_g2_train.txt' for k in ARMS] + [f'data/dfire_{k}_g2.yaml' for k in ARMS] + [REP]
assert not any(os.path.exists(p) for p in new), [p for p in new if os.path.exists(p)]
for k, xs in S.items():
    open(f'{L}/{k}.txt', 'x').write(''.join(x + '\n' for x in xs)); open(f'{L}/{k}.txt.md5', 'x').write(f'{md5(xs)}  {k}.txt\n'); print(f'{k:22s} n={len(xs):5d} md5={md5(xs)[:8]}')
os.makedirs(REP)
for k in range(100):
    for p in g[:10]: os.symlink(p, f'{REP}/r{k:03d}_{os.path.basename(p)}')
ref = open('data/dfire_n3c1000_g2.yaml').read()
for k, xs in ARMS.items():
    assert len(set(xs)) == len(xs) or k == 'nGr10x100'
    open(f'{L}/dfire_{k}_g2_train.txt', 'x').write(''.join(x + '\n' for x in tr + xs)); y = ref.replace('dfire_n3c1000_g2_train.txt', f'dfire_{k}_g2_train.txt'); assert k in y; open(f'data/dfire_{k}_g2.yaml', 'x').write(y)
    print(f'train {k:10s} = 13776 + {len(xs)} = {13776 + len(xs)}  md5(neg)={md5(xs)[:8]}')
assert not set(hn) & set(g)
