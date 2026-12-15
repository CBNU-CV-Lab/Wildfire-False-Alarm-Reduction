#!/usr/bin/env python
"""문서 79 재추출 반복 확장 — make_rs24_lists.py(문서 76)와 같은 순열의 다음 1,000장을 세 번째 목록 rC 로 만든다(rA·rB·기존 G1000과 겹치지 않음).
  후보 = g10000[1000:] (기존 G1000 = g10000[:1000] 과 겹치지 않음; g10000 md5 2e2d0516, 불·연기 캡션·육안 제외는 동결 단계에서 이미 적용).
  RandomState(261020).permutation(후보) → rA = [0:1000], rB = [1000:2000], rC = [2000:3000] (서로 겹치지 않음; rA·rB 는 기존 md5 와 대조만).
  목록 rC 에 기존 G arm 과 같은 구성:
    nGc1000<X>    = X[:1000]
    nGr100x10<X>  = X[:100] 을 10회 반복 (심링크 사본 gpool/<x>_rep100x10/images/r{k:02d}_<basename>, 1,000개)
    nGr30x33<X>   = X[:30] 을 33회 + X[:10] 1회 (기존 rep30x33 과 같은 r00~r32 전부 + r33 앞 10장 = 1,000개)
  학습 리스트 = dfire_g2_train(13,776) + 위 1,000 = 14,776. yaml 은 dfire_nGc1000_g2.yaml 의 리스트 이름만 바꿈.
  산출(새 파일만, 있으면 중단): data/lists/g1000_rC.txt(+md5), gpool/rC_rep{100x10,30x33}/images/*,
       data/lists/dfire_<tag>_g2_train.txt, data/dfire_<tag>_g2.yaml"""
import hashlib, os, numpy as np
# (원래 서버 저장소 루트로 이동하던 줄; 저장소 루트에서 실행)
L = 'data/lists'; md5 = lambda xs: hashlib.md5(''.join(x + '\n' for x in xs).encode()).hexdigest()
g = [l.strip() for l in open(f'{L}/g10000.txt') if l.strip()]; assert len(g) == 10000 and md5(g).startswith('2e2d0516')
g1000 = [l.strip() for l in open(f'{L}/g1000.txt') if l.strip()]; assert g[:1000] == g1000
tr = [l.strip() for l in open(f'{L}/dfire_g2_train.txt') if l.strip()]; assert len(tr) == 13776
cand = g[1000:]; perm = np.random.RandomState(261020).permutation(len(cand))
ALL = {'rA': [cand[i] for i in perm[:1000]], 'rB': [cand[i] for i in perm[1000:2000]], 'rC': [cand[i] for i in perm[2000:3000]]}
for x in ('rA', 'rB'): assert md5(ALL[x]) == open(f'{L}/g1000_{x}.txt.md5').read().split()[0], x
LISTS = {'rC': ALL['rC']}
assert not set(ALL['rC']) & (set(ALL['rA']) | set(ALL['rB']) | set(g1000))
tmpl = open('data/dfire_nGc1000_g2.yaml').read(); assert 'dfire_nGc1000_g2_train.txt' in tmpl
def rep(x, n, k, extra):
    d = os.path.abspath(f'gpool/{x}_rep{n}x{k}/images'); assert not os.path.exists(d), d; os.makedirs(d)
    out = []
    for r in range(k):
        for p in LISTS[x][:n]: out.append((r, p))
    for p in LISTS[x][:extra]: out.append((k, p))
    paths = []
    for r, p in out:
        q = f'{d}/r{r:02d}_{os.path.basename(p)}'; os.symlink(p, q); paths.append(q)
    assert len(paths) == 1000 == len(set(paths)); return paths
for x, xs in LISTS.items():
    lst = f'{L}/g1000_{x}.txt'; assert not os.path.exists(lst), lst
    open(lst, 'x').write(''.join(p + '\n' for p in xs)); open(lst + '.md5', 'x').write(f'{md5(xs)}  g1000_{x}.txt\n')
    arms = {f'nGc1000{x}': xs, f'nGr100x10{x}': rep(x, 100, 10, 0), f'nGr30x33{x}': rep(x, 30, 33, 10)}
    for tag, items in arms.items():
        trl = f'{L}/dfire_{tag}_g2_train.txt'; ym = f'data/dfire_{tag}_g2.yaml'
        assert not os.path.exists(trl) and not os.path.exists(ym), (trl, ym)
        open(trl, 'x').write(''.join(p + '\n' for p in tr + items))
        open(ym, 'x').write(tmpl.replace('dfire_nGc1000_g2_train.txt', f'dfire_{tag}_g2_train.txt'))
        uniq = len(set(os.path.basename(p).split('_', 1)[1] if '_rep' in p else os.path.basename(p) for p in items))
        print(f'{tag}: 고유 {uniq} / 표본 {len(items)} | train {len(tr) + len(items)}')
    print(f'g1000_{x}: md5 {md5(xs)[:8]}')
