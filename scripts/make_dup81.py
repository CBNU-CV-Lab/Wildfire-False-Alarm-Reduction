#!/usr/bin/env python
"""문서 81 step 맞춘 대조 DUP<N> arm 리스트(N = 250·500) — make_dupN.py(문서 79)를 그대로 복사하고 허용 N만 바꿈(기존 파일은 수정하지 않음).
사용: python make_dup81.py <N>
D-Fire train(공식 fold-1 g2, 13,776장) 중 라벨이 비어 있는(무화재) 6,223장에서 default_rng(42)로 N장을 뽑아 **한 번 더** 학습 리스트에 넣는다.
같은 경로를 두 번 적으면 로더·캐시가 중복을 합칠 수 있으므로 심링크 사본(dup<N>/images/dup_<원본명>, 라벨 파일 없음 = background)으로 넣는다.
학습 리스트 13,776 + N = G<N>(nGc<N>)·S<N>(n3c<N>) 과 같은 장수 → 같은 epoch 수에서 같은 step 수.
산출(새 파일만, 있으면 중단): dup<N>/images/*, data/lists/dup<N>.txt(+.md5), data/lists/dfire_ndup<N>_g2_train.txt, data/dfire_ndup<N>_g2.yaml"""
import hashlib, os, sys, numpy as np
N = int(sys.argv[1]); assert N in (250, 500)
# (원래 서버 저장소 루트로 이동하던 줄; 저장소 루트에서 실행)
TR = 'data/lists/dfire_g2_train.txt'; OUT = f'data/lists/dup{N}.txt'; LST = f'data/lists/dfire_ndup{N}_g2_train.txt'; YML = f'data/dfire_ndup{N}_g2.yaml'; DST = os.path.abspath(f'dup{N}/images')
tr = [l.strip() for l in open(TR) if l.strip()]; assert len(tr) == 13776
def empty(p):
    lp = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
    return (not os.path.exists(lp)) or os.path.getsize(lp) == 0 or not open(lp).read().strip()
neg = sorted(p for p in tr if empty(p)); print(f'D-Fire train {len(tr)} | fire-free {len(neg)} ({len(neg)/len(tr)*100:.1f}%)'); assert len(neg) >= N
pick = sorted(np.random.default_rng(42).choice(len(neg), N, replace=False)); src = [neg[i] for i in pick]
assert not os.path.exists(DST) and not os.path.exists(OUT) and not os.path.exists(LST) and not os.path.exists(YML), '이미 있음'
os.makedirs(DST); dup = []
for p in src:
    q = f'{DST}/dup_{os.path.basename(p)}'; os.symlink(p, q); dup.append(q)
assert len(set(dup)) == N
txt = ''.join(p + '\n' for p in src); open(OUT, 'x').write(txt); md5 = hashlib.md5(txt.encode()).hexdigest(); open(OUT + '.md5', 'x').write(f'{md5}  dup{N}.txt\n')
open(LST, 'x').write(''.join(p + '\n' for p in tr + dup))
ref = open('data/dfire_ndup1000_g2.yaml').read(); open(YML, 'x').write(ref.replace('dfire_ndup1000_g2_train.txt', f'dfire_ndup{N}_g2_train.txt')); assert f'ndup{N}' in open(YML).read()
d1 = set(l.strip() for l in open('data/lists/dup1000.txt') if l.strip())
print(f'dup{N} md5 {md5} | train list {len(tr)+len(dup)} -> {LST} | {YML} | DUP1000과 겹침 {len(d1 & set(src))}/1000 | 기대 학습 장수 {13776 + N}')
