#!/usr/bin/env python3
"""Fire R1 E1 대체 구성 목록 생성(문서 93 §1-2). 맥미니에서 실행, 서버 저장소 루트 기준 절대경로로 출력(NEG_ROOT 환경변수).

S3600을 만든 원래 셔플 순서는 남아 있지 않다(hn*.txt는 이름순 저장, 생성 스크립트 없음). 그래서 장면마다 다음 순서로 다시 세운다.
  사다리 단계: hn250 → hn500\\hn250 → hn1000\\hn500 → hn2000\\hn1000 → hn3600\\hn2000 → 풀\\hn3600
  단계 안: 이름순 정렬 뒤 random.Random(0).shuffle
  앞에서부터 장면별 장수만큼 뽑는다.
이렇게 하면 S3600의 포함 관계를 최대한 유지한다(대체안 장수 ≤ S3600 장수인 장면은 S3600의 부분집합, 더 많은 장면은 S3600 전체를 포함).
A안의 화산은 기존 풀 446장 전부 + 추가 수집 검수 "유지"를 검수 번호 순서로 앞에서 454장이다.

사용:
  e1_alt_lists.py B <lists_dir> <out_dir>
  e1_alt_lists.py A <lists_dir> <out_dir> <review_keep.txt>   # review_keep.txt = 검수에서 유지한 파일명(검수 번호 순서)
"""
import csv, hashlib, os, random, sys
from collections import Counter, defaultdict

PLAN = {'B': ('n3bal3600', {'수계': 1051, '화산': 446, '눈얼음': 1051, '안개증기': 1052}),
        'A': ('n3eq3600', {'수계': 900, '화산': 900, '눈얼음': 900, '안개증기': 900})}
TIERS = ['hn250', 'hn500', 'hn1000', 'hn2000', 'hn3600']
NEG = os.path.join(os.environ.get('NEG_ROOT', os.getcwd()), 'neg3/images/')
NEWV = os.path.join(os.environ.get('NEG_ROOT', os.getcwd()), 'neg3_volcext/images/')

def main():
    which, L, out = sys.argv[1], sys.argv[2], sys.argv[3]
    tag, want = PLAN[which]
    M = list(csv.DictReader(open(f'{L}/hn_membership_260831.csv')))
    assert len(M) == 5010
    order = defaultdict(list)
    for t in want:
        rows = [r for r in M if r['type2'] == t]
        prev = set()
        for tier in TIERS + ['rest']:
            cur = {r['filename'] for r in rows if (tier == 'rest' or r[tier] == 'True')} - prev
            part = sorted(cur); random.Random(0).shuffle(part); order[t] += part; prev |= cur
        assert len(order[t]) == len(rows) == len(set(order[t]))
    pick = {t: order[t][:min(want[t], len(order[t]))] for t in want}
    new_v = []
    if which == 'A':
        keep = [l.strip() for l in open(sys.argv[4]) if l.strip()]
        need = want['화산'] - len(pick['화산'])
        assert len(keep) >= need, f'유지 {len(keep)}장 < 필요 {need}장'
        new_v = keep[:need]
    for t in want:
        assert len(pick[t]) + (len(new_v) if t == '화산' else 0) == want[t], t
    s3600 = {r['filename'] for r in M if r['hn3600'] == 'True'}
    dfire = [l.rstrip('\n') for l in open(f'{L}/dfire_g2_train.txt') if l.strip()]
    assert len(dfire) == 13776
    neg = [NEG + f for t in want for f in pick[t]] + [NEWV + f for f in new_v]
    allf = [os.path.basename(x) for x in neg]
    assert len(neg) == 3600 and len(set(allf)) == 3600, '중복'   # 기존 풀에는 대소문자만 다른 9쌍이 서로 다른 이미지로 있다(리눅스에서는 별개 파일)
    pool_lower = {r['filename'].lower() for r in M}
    assert not any(f.lower() in pool_lower for f in new_v), '추가 수집 파일명이 기존 풀과 대소문자 충돌'
    os.makedirs(out, exist_ok=True)
    dst = f'{out}/dfire_{tag}_g2_train.txt'
    open(dst, 'w').write('\n'.join(dfire + neg) + '\n')
    md5 = hashlib.md5(open(dst, 'rb').read()).hexdigest()
    ov = Counter(t for t in want for f in pick[t] if f in s3600)
    with open(f'{out}/E1_config_{tag}.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['list', 'md5', 'scene', 'n', 'from_pool', 'from_new_collection', 'overlap_S3600', 'new_vs_S3600'])
        for t in want:
            nn = len(new_v) if t == '화산' else 0
            w.writerow([os.path.basename(dst), md5, t, want[t], len(pick[t]), nn, ov[t], want[t] - ov[t]])
    open(f'{out}/{tag}_neg_order.txt', 'w').write('\n'.join(f'{t}\t{f}' for t in want for f in pick[t]) + '\n' + ''.join(f'화산\tNEW\t{f}\n' for f in new_v))
    print(f'{dst} lines {len(dfire) + len(neg)} md5 {md5}')
    for t in want: print(f'  {t}: {want[t]} (풀 {len(pick[t])}, 추가수집 {len(new_v) if t == "화산" else 0}) S3600 겹침 {ov[t]}')
    print(f'  합계 겹침 {sum(ov.values())} / 새 이미지 {3600 - sum(ov.values())}')

if __name__ == '__main__':
    main()
