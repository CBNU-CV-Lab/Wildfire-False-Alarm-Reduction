#!/usr/bin/env python
"""문서 84 화재 이미지 복제 대조 DUPP<N> arm 리스트(N = 2000·3600) — make_dup81.py(문서 81)를 복사해 뽑는 모집단을 무화재 → 화재 포함 이미지로 바꿈(기존 파일은 수정하지 않음).
사용: python make_dupp84.py <N>
D-Fire train(공식 fold-1 g2, 13,776장) 중 라벨이 비어 있지 않은(화재/연기 박스 있음) 7,553장에서 default_rng(42)로 N장을 뽑아 **한 번 더** 학습 리스트에 넣는다.
DUP<N>(무화재 복제)과 같은 장수·같은 step이지만 복제 대상이 화재 이미지라 무화재 비중은 늘지 않는다(오히려 줄어듦) → DUP과 DUPP이 "순수 step 효과"를 양쪽에서 감싼다.
같은 경로를 두 번 적으면 로더·캐시가 중복을 합칠 수 있으므로 심링크 사본(dupp<N>/images/dup_<원본명> + dupp<N>/labels/dup_<원본명>.txt, 라벨도 심링크)으로 넣는다.
학습 리스트 13,776 + N = G<N>(nGc<N>)·S<N>(n3c<N>)·DUP<N>(ndup<N>) 과 같은 장수 → 같은 epoch 수에서 같은 step 수.
산출(새 파일만, 있으면 중단): dupp<N>/images/*, dupp<N>/labels/*, data/lists/dupp<N>.txt(+.md5), data/lists/dfire_ndupp<N>_g2_train.txt, data/dfire_ndupp<N>_g2.yaml"""
import hashlib, os, sys, numpy as np
N = int(sys.argv[1]); assert N in (2000, 3600)
# (원래 서버 저장소 루트로 이동하던 줄; 저장소 루트에서 실행)
TR = 'data/lists/dfire_g2_train.txt'; OUT = f'data/lists/dupp{N}.txt'; LST = f'data/lists/dfire_ndupp{N}_g2_train.txt'; YML = f'data/dfire_ndupp{N}_g2.yaml'
DST = os.path.abspath(f'dupp{N}/images'); DSTL = os.path.abspath(f'dupp{N}/labels')
tr = [l.strip() for l in open(TR) if l.strip()]; assert len(tr) == 13776
def lab(p): return p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
def empty(p):
    lp = lab(p); return (not os.path.exists(lp)) or os.path.getsize(lp) == 0 or not open(lp).read().strip()
pos = sorted(p for p in tr if not empty(p)); neg_n = len(tr) - len(pos)
print(f'D-Fire train {len(tr)} | fire-containing {len(pos)} ({len(pos)/len(tr)*100:.1f}%) | fire-free {neg_n}'); assert len(pos) == 7553 and len(pos) >= N
pick = sorted(np.random.default_rng(42).choice(len(pos), N, replace=False)); src = [pos[i] for i in pick]
assert not os.path.exists(DST) and not os.path.exists(DSTL) and not os.path.exists(OUT) and not os.path.exists(LST) and not os.path.exists(YML), '이미 있음'
os.makedirs(DST); os.makedirs(DSTL); dup = []; nbox = 0
for p in src:
    q = f'{DST}/dup_{os.path.basename(p)}'; os.symlink(p, q); dup.append(q)
    ql = f'{DSTL}/dup_{os.path.basename(p).rsplit(".", 1)[0]}.txt'; os.symlink(lab(p), ql); nbox += sum(1 for l in open(ql) if l.strip())
assert len(set(dup)) == N and len(os.listdir(DSTL)) == N
txt = ''.join(p + '\n' for p in src); open(OUT, 'x').write(txt); md5 = hashlib.md5(txt.encode()).hexdigest(); open(OUT + '.md5', 'x').write(f'{md5}  dupp{N}.txt\n')
open(LST, 'x').write(''.join(p + '\n' for p in tr + dup))
ref = open('data/dfire_ndup1000_g2.yaml').read(); open(YML, 'x').write(ref.replace('dfire_ndup1000_g2_train.txt', f'dfire_ndupp{N}_g2_train.txt')); assert f'ndupp{N}' in open(YML).read()
dn = set(l.strip() for l in open(f'data/lists/dup{N}.txt') if l.strip())
print(f'dupp{N} md5 {md5} | train list {len(tr)+len(dup)} -> {LST} | {YML} | 복제 박스 {nbox} | DUP{N}(무화재)과 겹침 {len(dn & set(src))}(0이어야 함) | 기대 학습 장수 {13776 + N} | 학습 리스트 무화재 비중 {neg_n/(13776+N)*100:.1f}% (DUP{N}: {(neg_n+N)/(13776+N)*100:.1f}%, Base: {neg_n/13776*100:.1f}%)')
