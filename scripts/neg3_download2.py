"""neg3 2단계 v2: 층화 선별 → throttled 다운로드 → manifest. P1 방화벽 포함."""
import argparse, collections, csv, json, glob, os, random, re, threading, time
import urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument('--total', type=int, default=6000)
ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--delay', type=float, default=0.35)   # 요청 간 최소 간격(전역)
ap.add_argument('--probe', type=int, default=0)        # >0이면 N건만 시험
a = ap.parse_args()

OUT, MAN = 'neg3/images', 'neg3/manifest.csv'
UA = {'User-Agent': 'wildfire-fp-research/1.0 (academic false-positive study; contact via institution)'}
FORBIDDEN = ('places365', 'places_365', 'val_256')
RK = ('lava', 'eruption', 'night', 'glow', 'magma', 'incandescen', 'molten')
RATIO = {'A': .40, 'A2': .10, 'B': .30, 'C': .20}
os.makedirs(OUT, exist_ok=True)

items = {}
for f in sorted(glob.glob('neg3/meta_*.json')):
    for it in json.load(open(f)):
        items.setdefault(it['title'], it)
for it in items.values():
    s = (it['url'] + it['title']).lower()
    assert not any(k in s for k in FORBIDDEN), 'P1 위반: %s' % it['title']

# ---- 층화 선별: 군별 목표치, 군 안에서는 카테고리 균등 ----
by = collections.defaultdict(lambda: collections.defaultdict(list))
for it in items.values():
    if it['group'] == 'A2' and any(k in it['title'].lower() for k in RK):
        continue                                   # R등급 후보 제외
    by[it['group']][it['category']].append(it)
random.seed(0)
sel = []
for g, need in [(g, round(a.total * RATIO[g])) for g in ('A2','A','B','C')]:
    cats = by[g]
    for c in cats.values():
        random.shuffle(c)
    picked, i = [], 0
    while len(picked) < need and any(len(c) > i for c in cats.values()):
        for c in cats.values():
            if i < len(c) and len(picked) < need:
                picked.append(c[i])
        i += 1
    print('%-3s 목표 %5d -> 선별 %5d (풀 %d, 카테고리 %d)'
          % (g, need, len(picked), sum(len(c) for c in cats.values()), len(cats)))
    sel += picked
if a.probe:
    sel = sel[:a.probe]
print('선별 총계 %d건' % len(sel), flush=True)

_lock, _last = threading.Lock(), [0.0]
def throttle():
    with _lock:
        w = a.delay - (time.time() - _last[0])
        if w > 0: time.sleep(w)
        _last[0] = time.time()

def fname(it):
    b = re.sub(r'[^A-Za-z0-9._-]', '_', it['title'].replace('File:', ''))
    return '%s_%s' % (it['group'], b[:110])

def grab(it):
    p = os.path.join(OUT, fname(it))
    if os.path.exists(p) and os.path.getsize(p) > 1024:
        return (it, 'skip', os.path.getsize(p))
    url = it['url'].split('?')[0]
    for k in range(5):
        throttle()
        try:
            d = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20).read()
            if len(d) < 1024: return (it, 'toosmall', 0)
            open(p, 'wb').write(d)
            return (it, 'ok', len(d))
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and k < 4:
                time.sleep(5 * (2 ** k)); continue
            return (it, 'http%d' % e.code, 0)
        except Exception as e:
            if k < 4: time.sleep(3 * (2 ** k)); continue
            return (it, type(e).__name__, 0)

rows, n, t0 = [], collections.Counter(), time.time()
with ThreadPoolExecutor(max_workers=a.workers) as ex:
    for i, (it, st, sz) in enumerate(ex.map(grab, sel), 1):
        n[st] += 1
        if st in ('ok', 'skip'):
            rows.append(dict(filename=fname(it), source='wikimedia_commons',
                source_id=it['title'], license=it['license'], category=it['category'],
                group=it['group'], grade='S?', decision='pending', note='',
                descurl=it.get('descurl', ''), bytes=sz, w=it.get('w', 0), h=it.get('h', 0)))
        if i % 200 == 0:
            r = i / max(time.time() - t0, 1)
            print('  %d/%d %s | %.1f/s ETA %.0f분' % (i, len(sel), dict(n), r, (len(sel)-i)/r/60), flush=True)
if rows:
    with open(MAN, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
print('완료 %s / manifest %d행 / %.2f GB' % (dict(n), len(rows), sum(r['bytes'] for r in rows)/1e9))
