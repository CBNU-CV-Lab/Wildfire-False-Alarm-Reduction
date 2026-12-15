#!/usr/bin/env python
"""문서 73 실험 2 — 같은 출처(COCO) 혼동 장면 1,000장 arm nCF1000.
  후보 = g10000[1000:] (g1000 과 겹치지 않음, 프로브·예비 제외; 불·연기 캡션·육안 제외는 동결 단계에서 이미 적용).
  장면 판정 = COCO train2017 캡션(5개) 정규식, 겹치면 희소한 군 우선(fog → snow_ice → water):
    fog_steam_cloud: fog*, mist*, steam*, cloud*, haze, hazy, smog, overcast
    snow_ice: snow*, ski*, ice, icy, frozen, glacier
    water: lake, river, ocean, sea, waterfall, beach, wave(s), harbor, pond, shore, surf*, boat*
  할당량 = 혼동 장면 풀(S) 정의(수계 40 / 화산 10 / 눈얼음 30 / 안개증기 20)에서 화산(COCO 없음)을 눈얼음으로 옮긴 water 400 / snow_ice 400 / fog 200.
  군 안에서는 g10000 순서(seed 42 고정)대로 앞에서부터. fog 가 200 미만이면 모자란 수를 water 에서 채운다.
  산출(새 파일만, 있으면 중단): data/lists/cf1000.txt(+md5), cf1000_groups.csv, data/lists/dfire_nCF1000_g2_train.txt, data/dfire_nCF1000_g2.yaml"""
import collections, hashlib, json, os, re, pandas as pd
L = 'data/lists'; md5 = lambda xs: hashlib.md5(''.join(x + '\n' for x in xs).encode()).hexdigest()
g = [l.strip() for l in open(f'{L}/g10000.txt') if l.strip()]; assert len(g) == 10000 and md5(g).startswith('2e2d0516')
tr = [l.strip() for l in open(f'{L}/dfire_g2_train.txt') if l.strip()]; assert len(tr) == 13776
cap = json.load(open('gpool/captions_train2017.json')); by = collections.defaultdict(list)
for a in cap['annotations']: by[a['image_id']].append(a['caption'].lower())
man = pd.read_csv('gpool/manifest_frozen.csv').set_index('file_name')
RX = {'fog_steam_cloud': r'\b(fog\w*|mist\w*|steam\w*|cloud\w*|haze|hazy|smog|overcast)\b', 'snow_ice': r'\b(snow\w*|ski\w*|ice|icy|frozen|glacier)\b',
      'water': r'\b(lake|river|ocean|sea|waterfall|beach|waves?|harbor|pond|shore|surf\w*|boat\w*)\b'}
cand = {k: [] for k in RX}
for p in g[1000:]:
    f = os.path.basename(p)[len('coco_'):]; assert man.loc[f, 'role'] == 'pool'; c = ' '.join(by[int(man.loc[f, 'image_id'])])
    for k in ('fog_steam_cloud', 'snow_ice', 'water'):
        if re.search(RX[k], c): cand[k].append(p); break
q = {'fog_steam_cloud': min(200, len(cand['fog_steam_cloud'])), 'snow_ice': 400}; q['water'] = 1000 - q['fog_steam_cloud'] - q['snow_ice']
assert all(len(cand[k]) >= q[k] for k in q), ({k: len(v) for k, v in cand.items()}, q)
sel = [(k, p) for k in ('water', 'snow_ice', 'fog_steam_cloud') for p in cand[k][:q[k]]]; xs = [p for _, p in sel]
assert len(set(xs)) == 1000 and not set(xs) & set(g[:1000])
for f in (f'{L}/cf1000.txt', f'{L}/dfire_nCF1000_g2_train.txt', 'data/dfire_nCF1000_g2.yaml', f'{L}/cf1000_groups.csv'): assert not os.path.exists(f), f
open(f'{L}/cf1000.txt', 'x').write(''.join(x + '\n' for x in xs)); open(f'{L}/cf1000.txt.md5', 'x').write(f'{md5(xs)}  cf1000.txt\n')
pd.DataFrame(sel, columns=['group', 'path']).to_csv(f'{L}/cf1000_groups.csv', index=False)
open(f'{L}/dfire_nCF1000_g2_train.txt', 'x').write(''.join(x + '\n' for x in tr + xs))
y = open('data/dfire_nGc1000_g2.yaml').read().replace('dfire_nGc1000_g2_train.txt', 'dfire_nCF1000_g2_train.txt'); assert 'nCF1000' in y; open('data/dfire_nCF1000_g2.yaml', 'x').write(y)
print(f'candidates {{k: len}} = { {k: len(v) for k, v in cand.items()} } | quota {q} | cf1000 md5 {md5(xs)[:8]} | train = 13776 + 1000 = {len(tr) + len(xs)}')
