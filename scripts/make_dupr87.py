#!/usr/bin/env python
"""문서 87 구성 유지 무작위 복제 대조 DUPR<N> arm 리스트(N = 2000·3600) — make_dupp84.py(a2b69c4a)를 복사해 뽑는 모집단을 "D-Fire train 전체, 무화재 비율 유지(층화)"로 바꿈(기존 파일은 수정하지 않음).
사용: python make_dupr87.py <N>
D-Fire train(공식 fold-1 g2, 13,776장 = 화재 포함 7,553 + 무화재 6,223, 무화재 45.2%)에서 default_rng(42)로 무화재 round(N·6223/13776)장 + 화재 포함 나머지 장을 뽑아 **한 번 더** 학습 리스트에 넣는다.
→ 학습 리스트의 무화재 비중이 Base(45.2%)와 같게 유지되고, 양성 박스는 비율대로 늘어난다. DUP<N>(무화재만)·DUPP<N>(화재만)과 같은 장수·같은 batch iteration.
심링크 사본(dupr<N>/images/dup_<원본명>; 라벨은 화재 포함 이미지만 dupr<N>/labels/dup_<원본명>.txt 심링크, 무화재는 DUP과 같이 라벨 없음 = background).
산출(새 파일만, 있으면 중단): dupr<N>/images/*, dupr<N>/labels/*, data/lists/dupr<N>.txt(+.md5), data/lists/dfire_ndupr<N>_g2_train.txt, data/dfire_ndupr<N>_g2.yaml"""
import hashlib, os, sys, numpy as np
N = int(sys.argv[1]); assert N in (2000, 3600)
# (원래 서버 저장소 루트로 이동하던 줄; 저장소 루트에서 실행)
TR = 'data/lists/dfire_g2_train.txt'; OUT = f'data/lists/dupr{N}.txt'; LST = f'data/lists/dfire_ndupr{N}_g2_train.txt'; YML = f'data/dfire_ndupr{N}_g2.yaml'
DST = os.path.abspath(f'dupr{N}/images'); DSTL = os.path.abspath(f'dupr{N}/labels')
tr = [l.strip() for l in open(TR) if l.strip()]; assert len(tr) == 13776
def lab(p): return p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
def empty(p):
    lp = lab(p); return (not os.path.exists(lp)) or os.path.getsize(lp) == 0 or not open(lp).read().strip()
pos = sorted(p for p in tr if not empty(p)); neg = sorted(p for p in tr if empty(p)); assert len(pos) == 7553 and len(neg) == 6223
n_neg = int(round(N * len(neg) / len(tr))); n_pos = N - n_neg
print(f'D-Fire train {len(tr)} | fire-containing {len(pos)} | fire-free {len(neg)} ({len(neg)/len(tr)*100:.1f}%) | 뽑는 수 무화재 {n_neg} + 화재 {n_pos} = {N}')
rng = np.random.default_rng(42)
src_neg = [neg[i] for i in sorted(rng.choice(len(neg), n_neg, replace=False))]; src_pos = [pos[i] for i in sorted(rng.choice(len(pos), n_pos, replace=False))]
src = src_neg + src_pos
assert not os.path.exists(DST) and not os.path.exists(DSTL) and not os.path.exists(OUT) and not os.path.exists(LST) and not os.path.exists(YML), '이미 있음'
os.makedirs(DST); os.makedirs(DSTL); dup = []; nbox = 0
for p in src:
    q = f'{DST}/dup_{os.path.basename(p)}'; os.symlink(p, q); dup.append(q)
    if p in set(src_pos):
        ql = f'{DSTL}/dup_{os.path.basename(p).rsplit(".", 1)[0]}.txt'; os.symlink(lab(p), ql); nbox += sum(1 for l in open(ql) if l.strip())
assert len(set(dup)) == N and len(os.listdir(DSTL)) == n_pos
txt = ''.join(p + '\n' for p in src); open(OUT, 'x').write(txt); md5 = hashlib.md5(txt.encode()).hexdigest(); open(OUT + '.md5', 'x').write(f'{md5}  dupr{N}.txt\n')
open(LST, 'x').write(''.join(p + '\n' for p in tr + dup))
ref = open('data/dfire_ndup1000_g2.yaml').read(); open(YML, 'x').write(ref.replace('dfire_ndup1000_g2_train.txt', f'dfire_ndupr{N}_g2_train.txt')); assert f'ndupr{N}' in open(YML).read()
dn = set(l.strip() for l in open(f'data/lists/dup{N}.txt') if l.strip()); dpp = set(l.strip() for l in open(f'data/lists/dupp{N}.txt') if l.strip())
tot = 13776 + N; neg_tot = len(neg) + n_neg
print(f'dupr{N} md5 {md5} | train list {len(tr)+len(dup)} -> {LST} | {YML} | 복제 박스 {nbox} | DUP{N}과 겹침 {len(dn & set(src))} · DUPP{N}과 겹침 {len(dpp & set(src))} | 기대 학습 장수 {tot} | 학습 리스트 무화재 비중 {neg_tot/tot*100:.1f}% (Base {len(neg)/13776*100:.1f}%, DUP{N} {(len(neg)+N)/tot*100:.1f}%, DUPP{N} {len(neg)/tot*100:.1f}%)')
