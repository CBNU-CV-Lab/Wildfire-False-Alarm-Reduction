"""neg3 1단계: Commons 카테고리 재귀 하강으로 파일 메타데이터만 수집.
다운로드 없음. 라이선스·출처를 manifest 필드로 확보한다.
"""
import json, os, sys, time, urllib.parse, urllib.request

API = 'https://commons.wikimedia.org/w/api.php'
UA = {'User-Agent': 'wildfire-fp-research/1.0 (academic false-positive study; contact via institution)'}
SLEEP, MAXTRY = 1.2, 5
OK_LIC = ('cc0', 'cc-by', 'cc by', 'public domain', 'pd-', 'cc-zero')
EXT = ('.jpg', '.jpeg', '.png')

# group: 문서 20 [C5] 층화. target = 4,000 기준 배분
TREE = {
    'A':  (1600, ['Waterfalls', 'Fountains', 'Geysers', 'Hot springs']),
    'A2': (400,  ['Volcanoes']),
    'B':  (1200, ['Glaciers', 'Icebergs', 'Crevasses', 'Snowfields', 'Tundra']),
    'C':  (800,  ['Fog', 'Steam', 'Clouds over mountains']),
}


def api(params):
    params.update(format='json', formatversion='2')
    url = API + '?' + urllib.parse.urlencode(params)
    for k in range(MAXTRY):
        try:
            req = urllib.request.Request(url, headers=UA)
            d = json.load(urllib.request.urlopen(req, timeout=30))
            time.sleep(SLEEP)
            return d
        except Exception as e:
            wait = SLEEP * (2 ** k)
            print('    retry %d (%s) %.1fs' % (k + 1, type(e).__name__, wait), flush=True)
            time.sleep(wait)
    return {}


def members(cat, kind):
    out, cont = [], None
    while True:
        p = dict(action='query', list='categorymembers', cmtitle='Category:' + cat,
                 cmtype=kind, cmlimit='500')
        if cont:
            p['cmcontinue'] = cont
        d = api(p)
        out += [m['title'] for m in d.get('query', {}).get('categorymembers', [])]
        cont = d.get('continue', {}).get('cmcontinue')
        if not cont or len(out) > 3000:
            return out


def info(titles):
    out = []
    for i in range(0, len(titles), 40):
        d = api(dict(action='query', titles='|'.join(titles[i:i+40]),
                     prop='imageinfo', iiprop='url|extmetadata|size',
                     iiurlwidth='1024'))
        for pg in d.get('query', {}).get('pages', []):
            ii = (pg.get('imageinfo') or [{}])[0]
            em = ii.get('extmetadata', {})
            lic = (em.get('LicenseShortName', {}).get('value') or '').strip()
            if not any(t in lic.lower() for t in OK_LIC):
                continue
            url = ii.get('thumburl') or ii.get('url')
            if not url or not url.lower().split('?')[0].endswith(EXT):
                continue
            out.append(dict(title=pg['title'], url=url, license=lic,
                            artist=(em.get('Artist', {}).get('value') or '')[:180],
                            descurl=ii.get('descriptionurl', ''),
                            w=ii.get('width', 0), h=ii.get('height', 0)))
        print('    meta %d/%d -> 통과 %d' % (min(i+40, len(titles)), len(titles), len(out)), flush=True)
    return out


def harvest(root, target, depth=2):
    seen_cat, files, queue = set(), [], [(root, 0)]
    while queue and len(files) < target * 3:
        cat, d = queue.pop(0)
        if cat in seen_cat:
            continue
        seen_cat.add(cat)
        f = members(cat, 'file')
        print('  [%s] d%d 파일 %d (누적 %d)' % (cat, d, len(f), len(files) + len(f)), flush=True)
        files += f
        if d < depth:
            for sub in members(cat, 'subcat')[:25]:
                queue.append((sub.replace('Category:', ''), d + 1))
    return list(dict.fromkeys(files))


if __name__ == '__main__':
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for grp, (target, roots) in TREE.items():
        if only and grp != only:
            continue
        per = max(1, target // len(roots))
        rows = []
        for r in roots:
            print('== %s / %s (목표 %d)' % (grp, r, per), flush=True)
            t = harvest(r, per)
            for m in info(t[:per * 3]):
                m.update(group=grp, category=r)
                rows.append(m)
        p = 'neg3/meta_%s.json' % grp
        json.dump(rows, open(p, 'w'), ensure_ascii=False, indent=1)
        print('>> %s : %d건 -> %s\n' % (grp, len(rows), p), flush=True)
