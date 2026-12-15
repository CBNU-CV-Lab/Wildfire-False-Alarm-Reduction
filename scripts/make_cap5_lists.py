#!/usr/bin/env python
"""용량 곡선 5 seed 완성(wave cap5, 10/15 사용자 결정 1번): G2000 arm 신설.
  G2000 = g10000(seed 42 고정 순서, md5 2e2d0516) prefix 2000 → g250 ⊂ g500 ⊂ g1000 ⊂ g2000 ⊂ g3600 ⊂ g10000 완전 중첩 유지.
  산출(새 파일만, 있으면 중단): data/lists/g2000.txt(+md5), data/lists/dfire_nGc2000_g2_train.txt, data/dfire_nGc2000_g2.yaml. 새 이미지 없음."""
import hashlib, os
L = 'data/lists'; md5 = lambda xs: hashlib.md5(''.join(x + '\n' for x in xs).encode()).hexdigest()
g = [l.strip() for l in open(f'{L}/g10000.txt') if l.strip()]; assert len(g) == 10000 and md5(g).startswith('2e2d0516')
tr = [l.strip() for l in open(f'{L}/dfire_g2_train.txt') if l.strip()]; assert len(tr) == 13776
for n, h in ((250, 'ca51a8b9'), (500, '9359a7fe'), (1000, '7bed23ce'), (3600, '380050c1')):
    assert md5([l.strip() for l in open(f'{L}/g{n}.txt') if l.strip()]).startswith(h) and md5(g[:n]).startswith(h), n
xs = g[:2000]; assert len(set(xs)) == 2000
new = [f'{L}/g2000.txt', f'{L}/g2000.txt.md5', f'{L}/dfire_nGc2000_g2_train.txt', 'data/dfire_nGc2000_g2.yaml']
assert not any(os.path.exists(p) for p in new), [p for p in new if os.path.exists(p)]
open(new[0], 'x').write(''.join(x + '\n' for x in xs)); open(new[1], 'x').write(f'{md5(xs)}  g2000.txt\n')
open(new[2], 'x').write(''.join(x + '\n' for x in tr + xs))
y = open('data/dfire_nGc1000_g2.yaml').read().replace('dfire_nGc1000_g2_train.txt', 'dfire_nGc2000_g2_train.txt'); assert 'nGc2000' in y; open(new[3], 'x').write(y)
print(f'g2000 n={len(xs)} md5={md5(xs)[:8]} | train nGc2000 = 13776 + 2000 = {len(tr) + len(xs)}')
