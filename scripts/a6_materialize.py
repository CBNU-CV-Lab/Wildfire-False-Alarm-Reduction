#!/usr/bin/env python3
"""Rebuild the training/evaluation list files and data YAMLs used in the study from the public lists.

The public lists (data/lists_public/) store dataset-relative identifiers such as
  dfire/train/AoF00000.jpg, coco/train2017/000000362677.jpg, openimages/validation/dc22d9aa88e1f558.jpg,
  commons/<file name>, fasdd/<file name>, skyfinder/<camera>/<file name>
This script maps them to your local copies and writes, relative to the repository root,
  data/lists/dfire_g2_{train,val,test}.txt               D-Fire fold-1 splits
  data/lists/dfire_<condition>_g2_train.txt              D-Fire train + the added negative images, in the original order
  data/dfire_g2.yaml, data/dfire_<condition>_g2.yaml     training YAMLs (val = D-Fire fold-1 val)
  data/dfire_g2_eval.yaml, data/dfire_g2_valdir_eval.yaml, data/dfire_g2_val_dir/images, data/fasdd.yaml   evaluation YAMLs
  data/lists/<eval list>.txt                             evaluation/probe lists
Every condition list in the study is the D-Fire training list followed by the added negative images.
Repeated entries (duplication and repeated-exposure conditions) were separate file copies/links in the study;
here they are recreated as symbolic links under data/materialized/<condition>/images/ (labels copied when present).

Usage (all roots are directories you prepared):
  python scripts/a6_materialize.py --dfire data/DFire --coco /path/to/coco/train2017 \
      --openimages /path/to/openimages/validation --commons /path/to/commons_images \
      --fasdd /path/to/FASDD [--skyfinder /path/to/skyfinder] [--conditions nGc3600 ndup3600 ...]
D-Fire keeps its original layout <dfire>/{train,test}/{images,labels}; the fold-1 validation images are in the train folder.
"""
import argparse, csv, glob, os, sys

ap = argparse.ArgumentParser()
ap.add_argument('--dfire', required=True)
ap.add_argument('--coco')
ap.add_argument('--openimages')
ap.add_argument('--commons')
ap.add_argument('--fasdd')
ap.add_argument('--skyfinder')
ap.add_argument('--conditions', nargs='*', help='subset of data/lists_public/train_negatives/<name>.txt (default: all)')
ap.add_argument('--check', action='store_true', help='fail if a referenced file does not exist')
A = ap.parse_args()
PUB = 'data/lists_public'
ROOTS = {'dfire': A.dfire, 'coco': A.coco, 'openimages': A.openimages, 'commons': A.commons,
         'fasdd': A.fasdd, 'skyfinder': A.skyfinder}
missing = []


def local(ident):
    src, rest = ident.split('/', 1)
    root = ROOTS.get(src)
    if not root:
        raise SystemExit(f'--{src} is required for {ident}')
    root = os.path.abspath(root)
    if src == 'dfire':                       # dfire/<split>/<file> -> <root>/<split>/images/<file>
        split, f = rest.split('/', 1)
        p = os.path.join(root, split, 'images', f)
    elif src in ('coco', 'openimages'):      # coco/train2017/<file> -> <root>/<file>
        p = os.path.join(root, rest.split('/', 1)[1])
    elif src == 'fasdd':
        p = os.path.join(root, 'images', rest)
    else:
        p = os.path.join(root, rest)
    if A.check and not os.path.exists(p):
        missing.append(p)
    return p


def label_of(p):
    a, b = p.rsplit('/images/', 1) if '/images/' in p else (None, None)
    return os.path.join(a, 'labels', os.path.splitext(b)[0] + '.txt') if a else None


def write(path, lines):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    open(path, 'w').write('\n'.join(lines) + '\n')


def yaml(path, train, val, test, names="['smoke', 'fire']", root=None):
    write(path, [f'path: {root or os.path.abspath(A.dfire)}', f'train: {train}', f'val: {val}', f'test: {test}',
                 'nc: 2', f'names: {names}'])


def main():
    os.makedirs('data/lists', exist_ok=True)
    split = {}
    for sp in ('train', 'val', 'test'):
        ids = [l.strip() for l in open(f'{PUB}/splits/dfire_{sp}.txt') if l.strip()]
        split[sp] = [local(i) for i in ids]
        write(f'data/lists/dfire_g2_{sp}.txt', split[sp])
    lst = lambda n: os.path.abspath(f'data/lists/{n}')
    yaml('data/dfire_g2.yaml', lst('dfire_g2_train.txt'), lst('dfire_g2_val.txt'), lst('dfire_g2_test.txt'))
    yaml('data/dfire_g2_eval.yaml', 'train/images', 'test/images', 'test/images')
    vd = 'data/dfire_g2_val_dir/images'
    os.makedirs(vd, exist_ok=True)
    os.makedirs('data/dfire_g2_val_dir/labels', exist_ok=True)
    for p in split['val']:
        for s, d in ((p, os.path.join(vd, os.path.basename(p))), (label_of(p), os.path.join('data/dfire_g2_val_dir/labels', os.path.basename(label_of(p) or '')))):
            if s and os.path.exists(s) and not os.path.lexists(d):
                os.symlink(s, d)
    yaml('data/dfire_g2_valdir_eval.yaml', 'train/images', os.path.abspath(vd), 'test/images')
    if A.fasdd:
        yaml('data/fasdd.yaml', 'annotations/YOLO_UAV/train.clean.txt', 'annotations/YOLO_UAV/val.clean.txt',
             'annotations/YOLO_UAV/test.clean.txt', names="['fire', 'smoke']", root=os.path.abspath(A.fasdd))
    conds = A.conditions or sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{PUB}/train_negatives/*.txt'))
    for c in conds:
        ids = [l.strip() for l in open(f'{PUB}/train_negatives/{c}.txt') if l.strip()]
        need = {i.split('/', 1)[0] for i in ids}
        if any(not ROOTS.get(s) for s in need):
            print(f'skip {c}: needs --{" --".join(sorted(s for s in need if not ROOTS.get(s)))}')
            continue
        used = set(split['train'])
        out = list(split['train'])
        k = 0
        rep = {}
        for i in ids:
            p = local(i)
            if p in used:                     # repeated entry -> distinct link (as in the study)
                k += 1
                rep[p] = rep.get(p, 0) + 1    # per-file repeat index keeps the links in file-name order
                d = os.path.abspath(f'data/materialized/{c}/images/r{rep[p]}_{os.path.basename(p)}')
                os.makedirs(os.path.dirname(d), exist_ok=True)
                if not os.path.lexists(d):
                    os.symlink(p, d)
                lab = label_of(p)
                if lab and os.path.exists(lab):
                    dl = label_of(d)
                    os.makedirs(os.path.dirname(dl), exist_ok=True)
                    if not os.path.lexists(dl):
                        os.symlink(lab, dl)
                p = d
            used.add(p)
            out.append(p)
        write(f'data/lists/dfire_{c}_g2_train.txt', out)
        yaml(f'data/dfire_{c}_g2.yaml', lst(f'dfire_{c}_g2_train.txt'), lst('dfire_g2_val.txt'), lst('dfire_g2_test.txt'))
        print(f'{c}: {len(out)} lines ({len(ids)} added, {k} repeated)')
    for f in sorted(glob.glob(f'{PUB}/eval/*.txt')):
        ids = [l.strip() for l in open(f) if l.strip()]
        need = {i.split('/', 1)[0] for i in ids}
        if all(ROOTS.get(s) for s in need):
            write(f'data/lists/{os.path.basename(f)}', [local(i) for i in ids])
    if missing:
        print(f'{len(missing)} referenced files not found, e.g. {missing[:3]}')
        sys.exit(1)


if __name__ == '__main__':
    main()
