#!/usr/bin/env python
"""HS arm seed 5 리스트 (문서 41 §3-C, 등록 개정: HS s3·s4 → s3·s4·s5, 결과 열람 전). 규칙은 s3·s4(9/28, ladder_lists_HS.csv)와 동일:
HARD에서 fire 쪽(fire>smoke, c≥0.10) 제외 → 같은 장면 차순위로 채움. 입력 = runs/hardness/s5/neg3_hardness.csv(A5000 baseline s5 마이닝). 기존 파일은 덮어쓰지 않는다(mode x)."""
import os, hashlib, pandas as pd
H = pd.read_csv('runs/hardness/s5/neg3_hardness.csv').drop_duplicates('filename').reset_index(drop=True); Q = H[H.hn1000].type.value_counts().to_dict(); assert sum(Q.values()) == 1000
bl = open('data/lists/dfire_g2_train.txt').read().splitlines(); ytxt = open('data/dfire_n3c1000_g2.yaml').read(); rows = []
for m in ('waam_s5', 'v8n_s5'):
    col = f'{m}_maxc'; fs = (H[f'{m}_maxc_fire'] > H[f'{m}_maxc_smoke']) & (H[col] >= .10)
    S = pd.concat([H[(H.type == t) & ~fs].sort_values([col, 'filename'], ascending=[False, True]).head(k) for t, k in Q.items()]); assert len(S) == 1000 and S.filename.is_unique
    L = [os.path.abspath(f'neg3/images/{f}') for f in S.filename]; open(f'data/lists/hardS1000_{m}.txt', 'x').write(''.join(x + '\n' for x in L))
    tp = f'data/lists/dfire_n3HS1000_{m}_g2_train.txt'; open(tp, 'x').write(''.join(x + '\n' for x in bl + L))
    open(f'data/dfire_n3HS1000_{m}_g2.yaml', 'x').write(ytxt.replace('dfire_n3c1000_g2_train.txt', os.path.basename(tp)))
    hard = set(os.path.basename(l.strip()) for l in open(f'data/lists/hard1000_{m}.txt')); Hh = H[H.filename.isin(hard)]
    rows.append(dict(miner=m, HS_hard=round((S[col] >= .25).mean(), 3), HARD_hard=round((Hh[col] >= .25).mean(), 3), HS_mean=round(S[col].mean(), 3), HARD_mean=round(Hh[col].mean(), 3),
                     HS_fireside=int(fs[S.index].sum()), HARD_fireside=int(fs[Hh.index].sum()), overlap_HARD=int(S.filename.isin(hard).sum()), md5=hashlib.md5('\n'.join(L).encode()).hexdigest()[:8]))
T = pd.DataFrame(rows); T.to_csv('runs/hardness/ladder_lists_HS_s5.csv', index=False, mode='x'); print(T.to_string(index=False))
