#!/usr/bin/env python
"""문서 77 step 맞춘 대조 DUP3600 arm 리스트 — make_dup1000.py(문서 43 §B)와 같은 규칙을 3,600장으로.
D-Fire train(공식 fold-1 g2, 13,776장) 중 라벨이 비어 있는(무화재) 6,223장에서 default_rng(42)로 3,600장을 뽑아 **한 번 더** 학습 리스트에 넣는다.
같은 경로를 두 번 적으면 로더·캐시가 중복을 합칠 수 있으므로 심링크 사본(dup3600/images/dup_<원본명>, 라벨 파일 없음 = background)으로 넣는다.
학습 리스트 13,776 + 3,600 = 17,376 = S3600(n3c3600)·G3600(nGc3600)과 같은 장수 → 같은 epoch 수에서 같은 step 수.
산출(새 파일만, 있으면 중단): dup3600/images/*, data/lists/dup3600.txt(+.md5), data/lists/dfire_ndup3600_g2_train.txt, data/dfire_ndup3600_g2.yaml"""
import hashlib, os, numpy as np
# (원래 서버 저장소 루트로 이동하던 줄; 저장소 루트에서 실행)
TR = 'data/lists/dfire_g2_train.txt'; OUT = 'data/lists/dup3600.txt'; LST = 'data/lists/dfire_ndup3600_g2_train.txt'; YML = 'data/dfire_ndup3600_g2.yaml'; DST = os.path.abspath('dup3600/images')
tr = [l.strip() for l in open(TR) if l.strip()]; assert len(tr) == 13776
def empty(p):
    lp = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
    return (not os.path.exists(lp)) or os.path.getsize(lp) == 0 or not open(lp).read().strip()
neg = sorted(p for p in tr if empty(p)); print(f'D-Fire train {len(tr)} | fire-free {len(neg)} ({len(neg)/len(tr)*100:.1f}%)'); assert len(neg) >= 3600
pick = sorted(np.random.default_rng(42).choice(len(neg), 3600, replace=False)); src = [neg[i] for i in pick]
assert not os.path.exists(DST) and not os.path.exists(OUT) and not os.path.exists(LST) and not os.path.exists(YML), '이미 있음'
os.makedirs(DST); dup = []
for p in src:
    q = f'{DST}/dup_{os.path.basename(p)}'; os.symlink(p, q); dup.append(q)
assert len(set(dup)) == 3600
txt = ''.join(p + '\n' for p in src); open(OUT, 'x').write(txt); md5 = hashlib.md5(txt.encode()).hexdigest(); open(OUT + '.md5', 'x').write(f'{md5}  dup3600.txt\n')
open(LST, 'x').write(''.join(p + '\n' for p in tr + dup))
ref = open('data/dfire_ndup1000_g2.yaml').read(); open(YML, 'x').write(ref.replace('dfire_ndup1000_g2_train.txt', 'dfire_ndup3600_g2_train.txt')); assert 'ndup3600' in open(YML).read()
d1 = set(l.strip() for l in open('data/lists/dup1000.txt') if l.strip())
print(f'dup3600 md5 {md5} | train list {len(tr)+len(dup)} -> {LST} | {YML} | DUP1000과 겹침 {len(d1 & set(src))}/1000')
