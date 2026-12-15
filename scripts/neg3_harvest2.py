"""neg3 메타 수집 v2 — CLI화. 원본 neg3_harvest.py의 api/members/info/harvest 재사용."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neg3_harvest import members, info, harvest

ap = argparse.ArgumentParser()
ap.add_argument('--cats', required=True, help='쉼표 구분 Commons 카테고리명')
ap.add_argument('--group', required=True, help='manifest group 값 (A/A2/B/C)')
ap.add_argument('--target', type=int, default=800)
ap.add_argument('--out', required=True)
ap.add_argument('--depth', type=int, default=2)
ap.add_argument('--probe', action='store_true', help='존재 확인만, imageinfo 호출 없음')
ap.add_argument('--force', action='store_true')
ap.add_argument('--sleep', type=float, default=2.0)
a = ap.parse_args()
import neg3_harvest as _nh; _nh.SLEEP = a.sleep

cats = [c.strip() for c in a.cats.split(',') if c.strip()]

if a.probe:
    print('%-28s %8s' % ('category', 'files@d0'))
    for c in cats:
        n = len(members(c, 'file'))
        sub = len(members(c, 'subcat'))
        flag = '  <-- 부재 의심' if n == 0 and sub == 0 else ''
        print('%-28s %8d  subcat=%d%s' % (c, n, sub, flag))
    sys.exit(0)

if os.path.exists(a.out) and not a.force:
    sys.exit('REFUSE: %s 존재. --force 또는 다른 --out 지정' % a.out)

per = max(1, a.target // len(cats))
rows = []
for c in cats:
    print('== %s / %s (목표 %d)' % (a.group, c, per), flush=True)
    t = harvest(c, per, depth=a.depth)
    for m in info(t[:per * 3]):
        m.update(group=a.group, category=c)
        rows.append(m)
    print('   누적 %d' % len(rows), flush=True)

seen, uniq = set(), []
for m in rows:
    if m['title'] not in seen:
        seen.add(m['title']); uniq.append(m)
json.dump(uniq, open(a.out, 'w'), ensure_ascii=False, indent=1)
print('>> %s : %d건(중복 제거 후) -> %s' % (a.group, len(uniq), a.out))
