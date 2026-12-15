#!/usr/bin/env python
"""wave 2(촘촘한 사다리, a5k_cap5.sh 헤더 (d) · 문서 64 §4-3 사용자 결정 10/16): G100·G300·G5000·G7000 arm 신설.
  모두 g10000(seed 42 고정 순서, md5 2e2d0516)의 prefix → g100 ⊂ g250 ⊂ g300 ⊂ g500 ⊂ g1000 ⊂ g2000 ⊂ g3600 ⊂ g5000 ⊂ g7000 ⊂ g10000 완전 중첩.
  g100.txt(기존, G100x10 arm 에 쓴 파일)가 prefix 100 과 같은지 확인하고 같으면 재사용(새 파일 안 만듦).
  산출(새 파일만, 있으면 중단): data/lists/g{300,5000,7000}.txt(+md5), data/lists/dfire_nGc{100,300,5000,7000}_g2_train.txt, data/dfire_nGc{100,300,5000,7000}_g2.yaml. 새 이미지 없음."""
import hashlib, os
L = 'data/lists'; md5 = lambda xs: hashlib.md5(''.join(x + '\n' for x in xs).encode()).hexdigest()
g = [l.strip() for l in open(f'{L}/g10000.txt') if l.strip()]; assert len(g) == 10000 and md5(g).startswith('2e2d0516')
tr = [l.strip() for l in open(f'{L}/dfire_g2_train.txt') if l.strip()]; assert len(tr) == 13776
for n, h in ((250, 'ca51a8b9'), (500, '9359a7fe'), (1000, '7bed23ce'), (2000, '4c17f729'), (3600, '380050c1')):
    assert md5([l.strip() for l in open(f'{L}/g{n}.txt') if l.strip()]).startswith(h) and md5(g[:n]).startswith(h), n
g100 = [l.strip() for l in open(f'{L}/g100.txt') if l.strip()]
print('g100.txt == g10000[:100]:', g100 == g[:100], md5(g100)[:8], md5(g[:100])[:8])
assert g100 == g[:100], 'g100.txt 가 prefix 가 아님 — 중첩 규칙 위반이므로 중단(사용자 확인 필요)'
out = []
for n in (100, 300, 5000, 7000):
    xs = g[:n]; assert len(set(xs)) == n
    lst = f'{L}/g{n}.txt'
    if n != 100:
        assert not os.path.exists(lst), lst
        open(lst, 'x').write(''.join(x + '\n' for x in xs)); open(lst + '.md5', 'x').write(f'{md5(xs)}  g{n}.txt\n')
    trl = f'{L}/dfire_nGc{n}_g2_train.txt'; ym = f'data/dfire_nGc{n}_g2.yaml'
    assert not os.path.exists(trl) and not os.path.exists(ym), (trl, ym)
    open(trl, 'x').write(''.join(x + '\n' for x in tr + xs))
    y = open('data/dfire_nGc2000_g2.yaml').read().replace('dfire_nGc2000_g2_train.txt', f'dfire_nGc{n}_g2_train.txt'); assert f'nGc{n}' in y; open(ym, 'x').write(y)
    out.append(f'G{n}: md5 {md5(xs)[:8]} | train = 13776 + {n} = {len(tr) + len(xs)}')
print('\n'.join(out))
