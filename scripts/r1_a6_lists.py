#!/usr/bin/env python
"""Fire R1 A6 공개용 목록 변환(서버 읽기 전용, 새 파일만 씀).

data/lists/ 의 학습·평가 목록(서버 절대경로)을 공개용 '출처/파일명' 형식으로 바꾼다.
  dfire/<split>/<file>            D-Fire(DFire2) 원본
  coco/train2017/<file>           COCO train2017
  openimages/validation/<id>.jpg  Open Images V7 validation
  commons/<file>                  Wikimedia Commons(혼동 장면 풀, E1 추가 화산)
  fasdd/<file>                    FASDD(0↔1 리맵본과 같은 파일명)
  places365/<file>, skyfinder/<cam>/<file> 등은 원래 데이터셋 상대경로
복제(DUP·반복 노출) 항목은 원본 파일로 되돌리고 같은 줄을 여러 번 적는다(학습 목록과 같은 다중도).

출력(runs/analysis_r1/a6/lists/)
  splits/dfire_{train,val,test}.txt
  train_negatives/<조건>.txt   = 조건 학습 목록 − D-Fire train(다중집합 차, 순서 유지)
  eval/<목록>.txt              = 평가·프로브 목록
  lists_manifest.csv           = 파일별 원본 목록 이름·원본 md5·줄 수·추가 줄 수·출처별 수
변환 못 한 경로가 하나라도 있으면 실패한다.
사용: python scripts/r1_a6_lists.py"""
import collections, csv, glob, hashlib, os, re, sys

SRC = 'data/lists'
OUT = 'runs/analysis_r1/a6/lists'
HOME = os.path.expanduser('~')


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


RULES = [
    (re.compile(r'/DFire2/(train|val|test)/images/([^/]+)$'), lambda m: f'dfire/{m[1]}/{m[2]}'),
    (re.compile(r'/gpool/images/coco_([^/]+)$'), lambda m: f'coco/train2017/{m[1]}'),
    (re.compile(r'/opool/images/oi_([^/]+)$'), lambda m: f'openimages/validation/{m[1]}'),
    (re.compile(r'/neg3(?:_volcext)?/images/([^/]+)$'), lambda m: f'commons/{m[1]}'),
    (re.compile(r'/fasdd_remap/images/([^/]+)$'), lambda m: f'fasdd/{m[1]}'),
    (re.compile(r'/FASDD[^/]*/.*?/images/([^/]+)$'), lambda m: f'fasdd/{m[1]}'),
    (re.compile(r'/places365[^/]*/(?:val_256/)?([^/]+\.jpg)$', re.I), lambda m: f'places365/val_256/{m[1]}'),
    (re.compile(r'/skyfinder_probe/(\d+)/\1/([^/]+)$'), lambda m: f'skyfinder/{m[1]}/{m[2]}'),
]


def resolve(line):
    p = line.strip()
    if not p:
        return None
    # 복제용 사본·심볼릭 링크는 원본으로 되돌린다
    if os.path.islink(p):
        p = os.path.realpath(p)
    m = re.search(r'/dup[a-z]*\d+/images/dup_([^/]+)$', p)
    if m:
        p = f'/DFire2/train/images/{m[1]}'
    for rx, f in RULES:
        m = rx.search(p)
        if m:
            return f(m)
    return 'UNMAPPED:' + p.replace(HOME, '~')


def convert(path):
    return [r for r in (resolve(l) for l in open(path)) if r is not None]


def ms_diff(full, base):
    c = collections.Counter(base)
    out = []
    for x in full:
        if c[x] > 0:
            c[x] -= 1
        else:
            out.append(x)
    missing = sum(v for v in c.values() if v > 0)
    return out, missing


def src_of(x):
    return x.split('/', 1)[0]


def main():
    for d in ('splits', 'train_negatives', 'eval'):
        os.makedirs(f'{OUT}/{d}', exist_ok=True)
    rows, bad = [], []
    base = convert(f'{SRC}/dfire_g2_train.txt')
    for sp in ('train', 'val', 'test'):
        src = f'{SRC}/dfire_g2_{sp}.txt'
        lines = convert(src)
        open(f'{OUT}/splits/dfire_{sp}.txt', 'w').write('\n'.join(lines) + '\n')
        rows.append(dict(kind='split', out=f'splits/dfire_{sp}.txt', source_list=os.path.basename(src), source_md5=md5(src),
                         source_lines=len(lines), out_lines=len(lines), base_missing=0,
                         by_source=';'.join(f'{k}:{v}' for k, v in sorted(collections.Counter(map(src_of, lines)).items()))))
        bad += [x for x in lines if x.startswith('UNMAPPED')]
    for src in sorted(glob.glob(f'{SRC}/dfire_*_train.txt')):
        name = os.path.basename(src)
        # n1 = 3080 세대 초기 음성(논문 결과에 쓰지 않음)
        if name in ('dfire_g2_train.txt', 'dfire_n1_g2_train.txt') or not name.endswith('_g2_train.txt'):
            continue
        cond = name[len('dfire_'):-len('_g2_train.txt')]
        lines = convert(src)
        add, missing = ms_diff(lines, base)
        open(f'{OUT}/train_negatives/{cond}.txt', 'w').write('\n'.join(add) + ('\n' if add else ''))
        rows.append(dict(kind='train_negatives', out=f'train_negatives/{cond}.txt', source_list=name, source_md5=md5(src),
                         source_lines=len(lines), out_lines=len(add), base_missing=missing,
                         by_source=';'.join(f'{k}:{v}' for k, v in sorted(collections.Counter(map(src_of, add)).items()))))
        bad += [x for x in add if x.startswith('UNMAPPED')]
    for name in ('fasdd_val_remap.txt', 'probe_G_coco3000.txt', 'skyfinder_probe600v2.txt'):
        src = f'{SRC}/{name}'
        if not os.path.exists(src):
            continue
        lines = convert(src)
        open(f'{OUT}/eval/{name}', 'w').write('\n'.join(lines) + '\n')
        rows.append(dict(kind='eval', out=f'eval/{name}', source_list=name, source_md5=md5(src), source_lines=len(lines),
                         out_lines=len(lines), base_missing=0,
                         by_source=';'.join(f'{k}:{v}' for k, v in sorted(collections.Counter(map(src_of, lines)).items()))))
        bad += [x for x in lines if x.startswith('UNMAPPED')]
    with open(f'{OUT}/lists_manifest.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} files -> {OUT}')
    if bad:
        print('UNMAPPED', len(bad), sorted(set(b.rsplit('/', 1)[0] for b in bad))[:20])
        sys.exit(1)
    miss = [r for r in rows if r['base_missing']]
    print('base_missing>0:', [(r['out'], r['base_missing']) for r in miss])


if __name__ == '__main__':
    main()
