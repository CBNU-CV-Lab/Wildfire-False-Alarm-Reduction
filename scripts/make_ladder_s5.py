#!/usr/bin/env python
"""ladder seed 5 리스트: runs/hardness/s5/neg3_hardness.csv(A5000 baseline s5 마이닝) → HARD/EASY 1000 × waam·v8n, HN1000 장면 쿼터, 규칙은 s3·s4와 동일."""
import os, hashlib, pandas as pd
H = pd.read_csv('runs/hardness/s5/neg3_hardness.csv').drop_duplicates('filename').reset_index(drop=True); Q = H[H.hn1000].type.value_counts().to_dict(); assert sum(Q.values()) == 1000
bl = open('data/lists/dfire_g2_train.txt').read().splitlines(); ytxt = open('data/dfire_n3c1000_g2.yaml').read(); rows = []
for key in ('waam_s5', 'v8n_s5'):
    col = f'{key}_maxc'; fs = (H[f'{key}_maxc_fire'] > H[f'{key}_maxc_smoke']) & (H[col] >= .10)
    for arm, tag in (('hard', 'H'), ('easy', 'E')):
        S = pd.concat([H[H.type == t].sort_values([col, 'filename'], ascending=[False, True]).head(k) if arm == 'hard' else H[(H.type == t) & (H[col] < .25)].sample(n=k, random_state=42) for t, k in Q.items()])
        assert len(S) == 1000 and S.filename.is_unique; L = [os.path.abspath(f'neg3/images/{f}') for f in S.filename]
        open(f'data/lists/{arm}1000_{key}.txt', 'w').write(''.join(x + '\n' for x in L))
        tp = f'data/lists/dfire_n3{tag}1000_{key}_g2_train.txt'; open(tp, 'w').write(''.join(x + '\n' for x in bl + L))
        open(f'data/dfire_n3{tag}1000_{key}_g2.yaml', 'w').write(ytxt.replace('dfire_n3c1000_g2_train.txt', os.path.basename(tp)))
        rows.append(dict(arm=arm, miner=key, hard=round((S[col] >= .25).mean(), 3), mean_maxc=round(S[col].mean(), 3), fireside=int(fs[S.index].sum()), md5=hashlib.md5('\n'.join(L).encode()).hexdigest()[:8]))
    R = H[H.hn1000]; rows.append(dict(arm='rand(HN1000)', miner=key, hard=round((R[col] >= .25).mean(), 3), mean_maxc=round(R[col].mean(), 3), fireside=int(fs[R.index].sum())))
T = pd.DataFrame(rows); T.to_csv('runs/hardness/ladder_lists_s5.csv', index=False); print(T.to_string(index=False))
