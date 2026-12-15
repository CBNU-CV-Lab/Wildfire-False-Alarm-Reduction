#!/usr/bin/env python
"""8~10장 공통 모듈 (지시서 0917 8·9·10장 원문 기준).
- 재-matching 규칙(9.4.3 / 10.6): image 내 detector_confidence 내림차순(동률 detection_id 오름차순) greedy, 동일 클래스, IoU≥0.50, GT 1개당 TP 1개(미매칭 GT 중 최대 IoU).
  → 7장 fuse_eval.match_image 와 동일 규칙(6장 counts.json 과 일치 검증 완료).
- threshold sweep: 관측 score 전부(중복 제거, 오름차순) + 최댓값 초과 1개(9.5.3 / 9.6.2). 0.01 격자 금지. 유지 조건 ≥.
- 선택 규칙(9.5.3 / 9.6.4): Fire·Smoke ΔR 각각 ≤ 1.0%p → FP 최소 → ΔR 합 최소 → 낮은 threshold. 동률 비교는 정수 연산(반올림 값 미사용).
- 지표(10.6 / 10.12.2): TP, FP, FPPI=FP/N_images(검출 0 이미지 포함), Precision, Overall/Fire/Smoke Recall, ΔR, Additional FN(GT 객체 단위, 10.8), Verifier 호출 수·비율.
원문 미규정 → 우리 결정(문서 39 기록): Verifier 호출 비율 = 호출 수 / 동일 detector-seed Detector-Default detection 수(c≥0.25). Overall Recall = (TP_Fire+TP_Smoke)/(GT_Fire+GT_Smoke).
"""
import glob, hashlib, json, os, numpy as np, pandas as pd
from PIL import Image

CLS = {0: 'Smoke', 1: 'Fire'}                     # 문서 37 §3 정본 (0=smoke, 1=fire)
CLASSES = ('Fire', 'Smoke')
KS = ('D', 'C', 'V', 'CV')                        # 후단 비교조건 (Detector-Default 제외)
COND_NAME = {'DEF': 'Detector-Default', 'D': 'Detector-Tuned', 'C': 'Calibration', 'V': 'Verifier', 'CV': 'Calibration+Verifier'}
SCORE_COL = {'D': 'detector_score', 'C': 'calibration_score', 'V': 'verifier_fusion_score', 'CV': 'calibration_verifier_score'}
SCORE_DEF = {'D': 'gD = c', 'C': 'gC = c_cal', 'V': 'gV = c × v', 'CV': 'gCV = c_cal × v'}
RUN_OF = {'YOLOv8n': 'v8n_dfireF1n3c3600_s{seed}', 'WAE-YOLO': 'waam_dfireF1n3c3600_s{seed}'}
DETS = ('YOLOv8n', 'WAE-YOLO'); SEEDS = (0, 1, 2)
EVAL_SETS = {'dfire_test': dict(label='D-Fire Test', n_images=4306, has_gt=True),
             'fasdd_clean_val_remap': dict(label='FASDD-UAV Validation', n_images=8365, has_gt=True),
             'places365': dict(label='Places365 Validation', n_images=36500, has_gt=False)}
FINAL = 'runs/verify7/final'
C_MIN, IOU_THR, DR_LIMIT_PP, EPS = 0.25, 0.5, 1.0, 1e-6
U_CANDS = (0.5, 0.6, 0.7, 0.8)
MATCH_RULE = dict(sort='image 내 detector_confidence 내림차순, 동률 detection_id 오름차순', class_match='예측 클래스 == GT 클래스',
                  iou='IoU >= 0.50', one_to_one='GT 1개당 TP 1개 (greedy, 미매칭 GT 중 최대 IoU)', fp='매칭 실패 detection = FP',
                  recall_denominator='평가집합 전체 GT 객체 수(클래스별)', fppi_denominator='평가집합 전체 이미지 수(검출 0 이미지 포함)',
                  keep_rule='score >= threshold 유지', note='7장 fuse_eval.match_image 와 동일 (6장 counts.json 일치 검증)')

md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.JPG', '.PNG')
parse_bbox = lambda s: [float(v) for v in json.loads(s)]


def find_image(img_root, image_id):
    for e in IMG_EXTS:
        p = os.path.join(img_root, image_id + e)
        if os.path.exists(p): return p
    raise FileNotFoundError(f'{image_id} not under {img_root}')

sig = lambda z: 1.0 / (1.0 + np.exp(-z))


def calibrate(c, T, eps=EPS):
    """8.5.2: c_cal = sigmoid(logit(clamp(c, ε, 1-ε)) / T). 원래 c 는 덮어쓰지 않음."""
    cc = np.clip(np.asarray(c, float), eps, 1 - eps); return sig(np.log(cc / (1 - cc)) / T)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def image_size(p):
    with Image.open(p) as im: return im.size   # (W, H), 헤더만 읽음


def label_path_for(img_path, lbl_dir=None):
    """YOLO 규약: .../images/x.jpg → .../labels/x.txt (없으면 x.clean.txt). lbl_dir 지정 시 그 디렉터리."""
    stem = os.path.splitext(os.path.basename(img_path))[0]
    d = lbl_dir or os.path.dirname(img_path).replace('/images', '/labels')
    for suf in ('.txt', '.clean.txt'):
        p = os.path.join(d, stem + suf)
        if os.path.exists(p): return p
    return None


def read_yolo_labels(lbl_path, W, H, image_id, swap=False):
    """→ [(gt_id, cls_name, [x1,y1,x2,y2])]. gt_id = <image_id>#<line idx>. W,H None 이면 box 없이 (개수 집계용). swap: 클래스 0↔1(FASDD 원본 매핑 → 정본)."""
    out = []
    if not lbl_path or not os.path.exists(lbl_path) or os.path.getsize(lbl_path) == 0: return out
    for k, ln in enumerate(open(lbl_path)):
        p = ln.split()
        if len(p) < 5: continue
        c, cx, cy, w, h = int(p[0]), *map(float, p[1:5]); c = 1 - c if swap else c
        box = None if W is None else [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
        out.append((f'{image_id}#{k}', CLS[c], box))
    return out


def build_gt(image_ids, lbl_path_fn, size_fn, swap=False):
    """image_ids 전체(검출 0 포함) → gt dict, ngt, gt_cls. size_fn(iid) → (W,H) 또는 None(검출 없는 이미지는 box 불필요)."""
    gt, gt_cls, ngt = {}, {}, {'Fire': 0, 'Smoke': 0}
    for iid in image_ids:
        sz = size_fn(iid); W, H = sz if sz else (None, None)
        rows = read_yolo_labels(lbl_path_fn(iid), W, H, iid, swap); gt[iid] = rows
        for gid, cl, _ in rows: gt_cls[gid] = cl; ngt[cl] += 1
    return gt, ngt, gt_cls


class Matcher:
    """detection df(image_id, detection_id, cls, box, c) + GT → keep 마스크별 재-matching."""

    def __init__(self, df, gt, ngt, gt_cls):
        df = df.copy(); df['_c'] = df.c.astype(float)
        self.df = df.sort_values(['image_id', '_c', 'detection_id'], ascending=[True, False, True], kind='mergesort').reset_index(drop=True)
        self.gt, self.ngt, self.gt_cls = gt, ngt, gt_cls
        self.cls = self.df.cls.values; self.box = [list(map(float, b)) for b in self.df.box]
        self.groups = {iid: g.index.values for iid, g in self.df.groupby('image_id', sort=False)}
        self.n = len(self.df)

    def match_image(self, iid, idx, keep, want=False):
        g = self.gt.get(iid, []); used = [False] * len(g); tf = ts = fp = 0; hits = []; fl = {}
        for i in idx:
            if not keep[i]: continue
            cl, bx = self.cls[i], self.box[i]; best, bj = 0.0, -1
            for j, (gid, gc, gb) in enumerate(g):
                if used[j] or gc != cl or gb is None: continue
                o = iou(bx, gb)
                if o > best: best, bj = o, j
            if bj >= 0 and best >= IOU_THR:
                used[bj] = True; hits.append(g[bj][0])
                if cl == 'Fire': tf += 1
                else: ts += 1
                if want: fl[i] = ('TP', g[bj][0], best)
            else:
                fp += 1
                if want: fl[i] = ('FP', '', best)
        return tf, ts, fp, hits, fl

    def state(self, keep, want=False):
        per = {}; tf = ts = fp = 0; hits = set(); fl = {}
        for iid, idx in self.groups.items():
            a, b, c, h, f = self.match_image(iid, idx, keep, want); per[iid] = (a, b, c); tf += a; ts += b; fp += c; hits.update(h)
            if want: fl.update(f)
        return dict(tp_fire=tf, tp_smoke=ts, fp=fp, per=per, hits=hits, flags=fl, n_kept=int(keep.sum()))

    def sweep(self, score, target):
        """target 내 관측 score 전부 + 최댓값 초과 1개를 threshold 로. 유지: score ≥ thr (target 밖은 항상 유지). 증분 재-matching."""
        keep = np.ones(self.n, bool); st = self.state(keep); per = dict(st['per']); tf, ts, fp = st['tp_fire'], st['tp_smoke'], st['fp']
        tidx = np.where(target)[0]; sc = np.asarray(score, float)
        assert not np.isnan(sc[tidx]).any(), 'threshold 대상 detection 에 score 결측'
        order = tidx[np.argsort(sc[tidx], kind='mergesort')]; uniq = np.unique(sc[tidx]) if len(tidx) else np.array([])
        iid_arr = self.df.image_id.values; rows = []; p = 0

        def remove_until(pred):
            nonlocal p, tf, ts, fp
            touched = set()
            while p < len(order) and pred(sc[order[p]]):
                keep[order[p]] = False; touched.add(iid_arr[order[p]]); p += 1
            for iid in touched:
                a, b, c, _, _ = self.match_image(iid, self.groups[iid], keep); oa, ob, oc = per[iid]
                tf += a - oa; ts += b - ob; fp += c - oc; per[iid] = (a, b, c)

        for thr in uniq:
            remove_until(lambda s: s < thr)
            rows.append(dict(thr=float(thr), above_max=False, tp_fire=tf, tp_smoke=ts, fp=fp, n_removed=int(p)))
        remove_until(lambda s: True)   # 최댓값보다 큰 후보 1개: 대상 전부 제거
        thr_amax = float(np.nextafter(uniq.max(), np.inf)) if len(uniq) else 1.0
        rows.append(dict(thr=thr_amax, above_max=True, tp_fire=tf, tp_smoke=ts, fp=fp, n_removed=int(p)))
        return pd.DataFrame(rows), st


def annotate(sw, base, ngt, limit=DR_LIMIT_PP):
    """ΔR(%p)·feasible·정수 동률키 부여. dRsum_key = (tf0-tf)*nS + (ts0-ts)*nF (ΔR 합 × nF·nS/100, 정수)."""
    nF, nS = ngt['Fire'], ngt['Smoke']; tf0, ts0 = base['tp_fire'], base['tp_smoke']
    sw = sw.copy(); sw['dR_fire_pp'] = (tf0 - sw.tp_fire) / nF * 100; sw['dR_smoke_pp'] = (ts0 - sw.tp_smoke) / nS * 100
    sw['feasible'] = ((tf0 - sw.tp_fire) * 100 <= limit * nF + 1e-9) & ((ts0 - sw.tp_smoke) * 100 <= limit * nS + 1e-9)
    sw['dRsum_key'] = (tf0 - sw.tp_fire) * nS + (ts0 - sw.tp_smoke) * nF
    return sw


def select_row(sw):
    """9.5.3 / 9.6.4: feasible 중 FP 최소 → ΔR 합 최소 → 낮은 thr. 없으면 None(9.8 점검 대상)."""
    f = sw[sw.feasible]
    if f.empty: return None
    return f.sort_values(['fp', 'dRsum_key', 'thr'], ascending=[True, True, True], kind='mergesort').iloc[0]


def metrics(st, base, ngt, gt_cls, n_images, n_default, n_calls):
    nF, nS = ngt['Fire'], ngt['Smoke']; tp = st['tp_fire'] + st['tp_smoke']; fp = st['fp']
    lost = base['hits'] - st['hits']; afF = sum(1 for g in lost if gt_cls[g] == 'Fire'); afS = len(lost) - afF
    rF, rS = st['tp_fire'] / nF if nF else float('nan'), st['tp_smoke'] / nS if nS else float('nan')
    bF, bS = base['tp_fire'] / nF if nF else float('nan'), base['tp_smoke'] / nS if nS else float('nan')
    return dict(TP=tp, FP=fp, FPPI=fp / n_images, Precision=tp / (tp + fp) if tp + fp else float('nan'),
                R_overall=tp / (nF + nS) if nF + nS else float('nan'), R_fire=rF, R_smoke=rS,
                dR_fire_pp=(bF - rF) * 100, dR_smoke_pp=(bS - rS) * 100, addFN_fire=afF, addFN_smoke=afS, addFN_total=afF + afS,
                fp_removed=base['fp'] - fp, fp_reduction_rate=(base['fp'] - fp) / base['fp'] if base['fp'] else float('nan'),
                n_kept=st['n_kept'], n_removed=n_default - st['n_kept'], verifier_calls=int(n_calls), verifier_call_ratio=n_calls / n_default if n_default else float('nan'))


def keep_mask(df, k, t, ud):
    """10.5 적용 규칙. df: c, calibrated_confidence, verifier_fusion_score, calibration_verifier_score."""
    c = df.c.values.astype(float)
    if k == 'DEF': return np.ones(len(df), bool)
    if k == 'D': return c >= t
    if k == 'C': return df.calibrated_confidence.values.astype(float) >= t
    band = (c >= C_MIN) & (c < ud); s = df[SCORE_COL[k]].values.astype(float)
    assert not np.isnan(s[band]).any(), f'{k}: 0.25≤c<u_d 구간에 score 결측'
    return (~band) | (np.nan_to_num(s, nan=-1.0) >= t)


def find_qstar(fuse_glob, ckpt_list=None):
    """Q* fuse 결과 디렉터리 → {(det,seed): dict(stem, fuse_dir, result)}. det-seed 당 정확히 1개여야 함."""
    dirs = [l.strip() for l in open(ckpt_list) if l.strip()] if ckpt_list else sorted(glob.glob(fuse_glob))
    found = {}
    for d in dirs:
        rp = os.path.join(d, 'result.json')
        if not os.path.exists(rp): continue
        r = json.load(open(rp)); key = (r['detector'], int(r['seed']))
        found.setdefault(key, []).append(dict(stem=os.path.basename(d.rstrip('/')), fuse_dir=d, result=r))
    bad = {k: [x['stem'] for x in v] for k, v in found.items() if len(v) != 1}
    missing = [k for k in [(d, s) for d in DETS for s in SEEDS] if k not in found]
    if bad or missing:
        raise SystemExit(f'Q* ckpt 식별 실패 — 중복 {bad} / 누락 {missing}. --ckpt_list 로 fuse 디렉터리 6개를 명시하세요.')
    return {k: v[0] for k, v in found.items()}


def places_meta(root='data/places365/meta'):
    """Places365 val 파일명 → 장면 범주. 없으면 None."""
    try:
        v = pd.read_csv(os.path.join(root, 'places365_val.txt'), sep=r'\s+', header=None, names=['f', 'cat'])
        cats = [l.split()[0] for l in open(os.path.join(root, 'categories_places365.txt'))]
        return dict(zip(v.f.map(os.path.basename), v.cat.map(lambda i: cats[i])))
    except Exception as e:
        print('WARN Places365 meta 없음:', e); return None
