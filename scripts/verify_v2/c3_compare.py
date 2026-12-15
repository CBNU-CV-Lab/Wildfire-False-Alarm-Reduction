#!/usr/bin/env python
"""C3 동일 조건 재평가 (문서 62 사전 등록, A5000 세대, 비정본·CPU).

교수 C3 실험절차(10/15) 단계 5~8·10 + 지시서 9장 정본 설정(final_config_0927_v1.json)을 A5000 detector에 그대로 적용한다.
읽는 것: detector eval 캐시(conf 0.10 per_box) · verifier v2 점수(scores_{in,ext}_<set>_c10.parquet) · GT 라벨 · Places365 메타 · 수동 판정 F_r3. 학습·추론 없음.

블록 = detector × state × seed: state base {waam,v8n}_dfireF1_s{3,4,5}_a5k / hn3600 ..._dfireF1n3c3600_s{3,4,5}_a5k (판정, 상태별 6블록) / g3600 ..._nGc3600 (V_ext3600to8000만, 참고 행).
조건(같은 DEF 목록 c ≥ 0.25 공유):
  DEF            c ≥ 0.25 전부 유지
  D              g = c,          g ≥ t
  C              g = c_cal,      g ≥ t          c_cal = σ(logit(c)/T), T = D-Fire Val DEF 목록 TP/FP로 BCE 최소화(8장 방식)
  Vin / Vext     g = c × v (0.25 ≤ c < u_d), c ≥ u_d 자동 유지, g ≥ t
  CVin / CVext   g = c_cal × v (호출 판단은 원래 c), 같은 u_d
u_d: detector × state × 변형(in/ext)별, 기준 seed 3에서 U = {0.5,0.6,0.7,0.8} 비교(g = c×v, calibration 미적용) → 예산 통과 → Val FP 최소 → ΔR합 최소 → 호출 수 최소 → 낮은 u. seed 4·5 고정. CV는 V와 같은 u_d.
t:   조건별 후보 = Val 관측 g 전부(중복 제거) + 자동 유지분만 남는 1개 → 예산(Fire·Smoke ΔR ≤ 1.0%p, DEF 대비) 통과 → Val FP 최소 → ΔR합 최소 → 낮은 t. 없으면 "없음".
매칭: 필터 후 다시 매칭. 이미지 안 detector c 내림차순(동률 pred_idx), 예측 클래스 = GT 클래스, IoU ≥ 0.5, GT 1:1 greedy(eval_harness.match_predictions 와 동일). FASDD GT 클래스 0↔1 리맵.
지표(외부 셋): 박스 FP, FPPI, 이미지 오경보율(Test 무라벨 2,005 / FASDD neither* 3,995 / Places365 exVolc 36,400), Fire·Smoke Recall, 추가 FN(GT 단위), FP/TP 제거율(DEF 라벨 기준; 클래스·c 구간·Places365 장면군), 호출 비율.
Places365 주 = exVolc 유지 검출 전부 FP; 민감도 = F_r3(p365_realfire_A_r3.txt) 제외.
판정: 문서 43 §D-4(상태별 블록 6, ln 비율 평균, 90% t CI, ±15% 동등). 대비 P1~P8.
사용: python scripts/verify_v2/c3_compare.py check [--one]
      python scripts/verify_v2/c3_compare.py run --tag 261016
"""
import re, argparse, hashlib, json, math, os, sys, time
import numpy as np, pandas as pd
from PIL import Image

R = 'runs/detect/runs'; V2 = 'runs/verify_v2'; OUT = 'runs/analysis_62'
C0 = 0.25; BUDGET = 0.01; U = (0.5, 0.6, 0.7, 0.8); USEED = 3; IOU = 0.5; MARGIN = math.log(1.15); EPS = 1e-6
DETS = ('waam', 'v8n'); SEEDS = (3, 4, 5); REF_SEEDS = (3, 4, 5)  # 문서 66: --seeds 는 Base·HN3600 상태에만, G3600 참고 행은 3·4·5 고정
STATES = {'base': '', 'hn3600': 'n3c3600'}; REF_STATE = {'g3600': 'nGc3600'}
SETS = {'val': 'dfire_val_c10', 'dtest': 'dfire_test_c10', 'fasdd': 'fasdd_clean_val_remap_c10', 'p365': 'places365_c10'}
LBL = {'dtest': 'D-Fire Test', 'fasdd': 'FASDD-UAV', 'p365': 'Places365 exVolc'}
CONDS = ('DEF', 'D', 'C', 'Vin', 'CVin', 'Vext', 'CVext'); CNAME = {'DEF': 'DEF', 'D': 'D', 'C': 'C', 'Vin': 'V-in', 'CVin': 'C+V-in', 'Vext': 'V-ext', 'CVext': 'C+V-ext'}
FASDD_LIST = os.path.join(os.environ.get('FASDD_ROOT', 'data/FASDD'), 'annotations/YOLO_UAV/val.clean.txt'); FASDD_MAP = {0: 1, 1: 0}
REALFIRE = 'runs/analysis_43/p365_realfire_A_r3.txt'; SCENE_MAP = 'data/lists/p365_scene_map_260831.json'
PCOLS = ['image_path', 'image_file', 'row_type', 'pred_idx', 'pred_cls', 'pred_conf', 'pred_x1', 'pred_y1', 'pred_x2', 'pred_y2', 'is_tp', 'is_fp']
CLSN = {1: 'fire', 0: 'smoke'}


def md5(p, n=None):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()[:8]


# ---------------- GT ----------------
def _lbl(img):
    parts = img.split('/'); i = len(parts) - 1 - parts[::-1].index('images'); parts[i] = 'labels'; return '/'.join(parts).rsplit('.', 1)[0] + '.txt'
def load_gt(images, cmap=None):
    """{image_file: list of (cls, [x1,y1,x2,y2])} (라벨 없음/빈 라벨 = [])"""
    G = {}
    for img in images:
        lp = _lbl(img); boxes = []
        if os.path.exists(lp):
            lines = [l.split() for l in open(lp, errors='ignore').read().splitlines() if l.strip()]
            lines = [q for q in lines if len(q) >= 5]
            if lines:
                with Image.open(img) as im: W, H = im.size
                for q in lines:
                    c = int(float(q[0])); c = cmap.get(c, c) if cmap else c; cx, cy, w, h = map(float, q[1:5])
                    boxes.append((c, [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
        G[os.path.basename(img)] = boxes
    return G
def gt_all(excluded_test):
    t0 = time.time(); G = {}
    d = 'data/dfire_g2_val_dir/images'; G['val'] = load_gt([f'{d}/{f}' for f in sorted(os.listdir(d))])
    d = 'data/DFire/test/images'; imgs = [f'{d}/{f}' for f in sorted(os.listdir(d)) if f not in excluded_test]; G['dtest'] = load_gt(imgs)
    G['fasdd'] = load_gt(fasdd_images(), FASDD_MAP)
    print('GT loaded', {k: len(v) for k, v in G.items()}, f'| {time.time() - t0:.0f}s', flush=True); return G
def fasdd_images():
    root = os.environ.get('FASDD_ROOT', 'data/FASDD'); out = []
    for l in open(FASDD_LIST):
        l = l.strip()
        if not l: continue
        l = re.sub(r'^.*/data/fasdd_remap/', root + '/', l)
        out.append(l if l.startswith('/') else f'{root}/{l}')
    return out


def iou_mat(P, Q):
    x1 = np.maximum(P[:, None, 0], Q[None, :, 0]); y1 = np.maximum(P[:, None, 1], Q[None, :, 1]); x2 = np.minimum(P[:, None, 2], Q[None, :, 2]); y2 = np.minimum(P[:, None, 3], Q[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = np.clip(P[:, 2] - P[:, 0], 0, None) * np.clip(P[:, 3] - P[:, 1], 0, None); b = np.clip(Q[:, 2] - Q[:, 0], 0, None) * np.clip(Q[:, 3] - Q[:, 1], 0, None)
    den = a[:, None] + b[None, :] - inter; return np.where(den <= 0, 0.0, inter / np.where(den <= 0, 1, den))


class SetData:
    """한 run·한 셋의 DEF 목록(c ≥ 0.25)과 GT. 재매칭·증분 스캔."""
    def __init__(self, df, G, neg_files, n_images):
        df = df.sort_values(['image_file', 'pred_conf', 'pred_idx'], ascending=[True, False, True], kind='stable').reset_index(drop=True)
        self.df = df; self.n = len(df); self.c = df.pred_conf.values; self.cls = df.pred_cls.values.astype(int); self.files = df.image_file.values
        self.box = df[['pred_x1', 'pred_y1', 'pred_x2', 'pred_y2']].values.astype(float)
        self.v_in = df.v_in.values if 'v_in' in df else None; self.v_ext = df.v_ext.values if 'v_ext' in df else None
        self.neg = np.array([f in neg_files for f in self.files]) if neg_files is not None else None; self.n_images = n_images
        self.img_of = np.zeros(self.n, dtype=int); self.imgs = []   # imgs: (start, end, gt_cls, iou) for images with GT
        starts = np.flatnonzero(np.r_[True, self.files[1:] != self.files[:-1]]); ends = np.r_[starts[1:], self.n]
        self.nGT = {0: 0, 1: 0}
        if G is not None:
            for f, b in G.items():
                for c, _ in b: self.nGT[c] += 1
        for k, (s, e) in enumerate(zip(starts, ends)):
            self.img_of[s:e] = k; boxes = G.get(self.files[s], []) if G is not None else []
            if boxes: self.imgs.append((s, e, np.array([c for c, _ in boxes]), iou_mat(self.box[s:e], np.array([b for _, b in boxes]))))
            else: self.imgs.append((s, e, None, None))

    def match_img(self, k, keep):
        s, e, gcls, M = self.imgs[k]
        if gcls is None: return np.zeros(e - s, dtype=bool)
        tp = np.zeros(e - s, dtype=bool); used = np.zeros(len(gcls), dtype=bool)
        for i in range(e - s):
            if not keep[s + i]: continue
            cand = (gcls == self.cls[s + i]) & ~used
            if cand.any():
                j = np.flatnonzero(cand)[np.argmax(M[i, cand])]
                if M[i, j] >= IOU: tp[i] = True; used[j] = True
        return tp

    def evaluate(self, keep):
        """keep(bool) → dict(tp_mask, TP by cls, FP, FP by cls, alarm)"""
        tp = np.zeros(self.n, dtype=bool)
        for k in range(len(self.imgs)):
            s, e, gcls, M = self.imgs[k]
            if gcls is not None and keep[s:e].any(): tp[s:e] = self.match_img(k, keep)
        fp = keep & ~tp; r = dict(tp_mask=tp, kept=int(keep.sum()), FP=int(fp.sum()))
        for c in (0, 1): r[f'TP_{CLSN[c]}'] = int((tp & (self.cls == c)).sum()); r[f'FP_{CLSN[c]}'] = int((fp & (self.cls == c)).sum())
        if self.neg is not None: r['alarm'] = int(len(set(self.files[keep & self.neg])))
        return r

    def scan(self, g):
        """g 내림차순으로 검출을 하나씩 넣으며(동률 묶음) 각 후보 t 에서 TP_fire·TP_smoke·FP·kept 기록. inf = 자동 유지분."""
        order = np.argsort(-g, kind='stable'); keep = np.zeros(self.n, dtype=bool); tpc = {0: 0, 1: 0}; fp = 0; rec = []
        img_tp = [None] * len(self.imgs); i = 0
        while i < self.n:
            t = g[order[i]]; j = i; touched = set()
            while j < self.n and g[order[j]] == t: keep[order[j]] = True; touched.add(self.img_of[order[j]]); j += 1
            for k in touched:
                s, e, gcls, M = self.imgs[k]
                if gcls is None: continue
                new = self.match_img(k, keep); old = img_tp[k]
                for c in (0, 1): tpc[c] += int((new & (self.cls[s:e] == c)).sum()) - (0 if old is None else int((old & (self.cls[s:e] == c)).sum()))
                img_tp[k] = new
            kept = j; fp = kept - tpc[0] - tpc[1]; rec.append((float(t), kept, tpc[1], tpc[0], fp)); i = j
        return rec   # (t, kept, TP_fire, TP_smoke, FP)


# ---------------- 로딩 ----------------
def run_name(det, state, seed): return f'{det}_dfireF1{(STATES | REF_STATE)[state]}_s{seed}_a5k'
def g3600_variants(run):
    """문서 65: g3600 상태는 V-in(scores_in_*) 이 있으면 ('in', 'ext3600to8000'), 없으면 ('ext3600to8000',)"""
    return ('in', 'ext3600to8000') if os.path.exists(f'{V2}/{run}/scores_in_dfire_val_c10.parquet') else ('ext3600to8000',)
def load_run(run, G, meta, variants=('in', 'ext')):
    """{set: SetData}; DEF 목록 = per_box pred & c ≥ 0.25, v 결합 1:1"""
    S = {}
    for key, es in SETS.items():
        p = pd.read_parquet(f'{R}/{run}/eval/{es}/per_box.parquet', columns=PCOLS); p = p[(p.row_type == 'pred') & (p.pred_conf >= C0)].copy()
        p['pred_idx'] = p.pred_idx.astype(int); p['pred_cls'] = p.pred_cls.astype(int)
        for vn in variants:
            q = pd.read_parquet(f'{V2}/{run}/scores_{vn}_{es}.parquet', columns=['image_path', 'pred_idx', 'pred_conf', 'v'])
            m = p.merge(q[['image_path', 'pred_idx', 'v']], on=['image_path', 'pred_idx'], how='left', validate='one_to_one')
            assert len(m) == len(p) and m.v.notna().all(), f'{run} {es} {vn}: v 결합 실패'
            p[f'v_{vn if vn in ("in", "ext") else "ext"}'] = m.v.values
        if key == 'p365':
            p = p[~p.image_file.isin(meta['volc'])]; S[key] = SetData(p, None, set(p.image_file.unique()), meta['N']['p365'])
        elif key == 'val': S[key] = SetData(p, G['val'], None, len(G['val']))
        elif key == 'dtest': S[key] = SetData(p, G['dtest'], meta['dtneg'], len(G['dtest']))
        else: S[key] = SetData(p, G['fasdd'], meta['fasneg'], len(G['fasdd']))
    return S
def load_meta():
    cats = [l.split()[0] for l in open('data/places365/meta/categories_places365.txt')]
    cat_of = {l.split()[0]: cats[int(l.split()[1])] for l in open('data/places365/meta/places365_val.txt')}
    volc = {f for f, c in cat_of.items() if c == '/v/volcano'}; assert len(volc) == 100, len(volc)
    smap = json.load(open(SCENE_MAP)); grp_of_cat = {c: g for g, cs in smap.items() for c in cs}
    realfire = set(l.strip() for l in open(REALFIRE) if l.strip())
    def lbl_empty(p): lp = _lbl(p); return (not os.path.exists(lp)) or not open(lp).read().strip()
    dtneg = set(os.path.basename(l.strip()) for l in open('data/lists/dfire_g2_test.txt') if l.strip() and lbl_empty(l.strip()))
    fasneg = set(os.path.basename(l) for l in fasdd_images() if os.path.basename(l).startswith('neither'))
    N = dict(p365=36500 - len(volc), fasdd=len(fasneg), dtest=len(dtneg)); assert N['dtest'] == 2005 and N['fasdd'] == 3995, N
    N['p365_A'] = N['p365'] - len(realfire - volc)
    return dict(cat_of=cat_of, grp_of_cat=grp_of_cat, volc=volc, realfire=realfire, dtneg=dtneg, fasneg=fasneg, N=N, scene_groups=list(smap))
def excluded_test(run):
    s = json.load(open(f'{R}/{run}/eval/dfire_test/summary.json')); return set(os.path.basename(e['image']) for e in s['excluded_images'])


# ---------------- 조건 점수 ----------------
def fit_T(c, y):
    from scipy.optimize import minimize_scalar
    z = np.log(np.clip(c, EPS, 1 - EPS) / (1 - np.clip(c, EPS, 1 - EPS))); y = y.astype(float)
    def bce(a):
        p = 1 / (1 + np.exp(-z / math.exp(a))); p = np.clip(p, EPS, 1 - EPS); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    r = minimize_scalar(bce, bounds=(-4, 4), method='bounded'); return math.exp(r.x)
def calib(c, T): z = np.log(np.clip(c, EPS, 1 - EPS) / (1 - np.clip(c, EPS, 1 - EPS))); return 1 / (1 + np.exp(-z / T))
def gscore(sd, cond, T=None, u=None):
    c = sd.c
    if cond == 'DEF': return np.full(sd.n, np.inf)
    if cond == 'D': return c.copy()
    if cond == 'C': return calib(c, T)
    v = sd.v_in if cond.endswith('in') else sd.v_ext; base = calib(c, T) if cond.startswith('CV') else c
    return np.where(c >= u, np.inf, base * v)
def pick_t(rec, needF, needS, r0F, r0S, nF, nS):
    """rec: scan 기록. 예산 통과 → FP 최소 → ΔR합 최소 → 낮은 t. 반환 (t, row) / (None, None)"""
    best = None
    for t, kept, tpF, tpS, fp in rec:
        if tpF < needF or tpS < needS: continue
        dr = (r0F - tpF / nF) + (r0S - tpS / nS); key = (fp, dr, t)
        if best is None or key < best[0]: best = (key, t, dict(kept=kept, TP_fire=tpF, TP_smoke=tpS, FP=fp))
    return (None, None) if best is None else (best[1], best[2])


# ---------------- 메인 ----------------
def run(A):
    from scipy import stats
    os.makedirs(OUT, exist_ok=True); lines = []
    def P(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)
    meta = load_meta(); runs_all = [(d, st, sd) for st in STATES for d in DETS for sd in SEEDS]; refs = [(d, 'g3600', sd) for d in DETS for sd in REF_SEEDS]
    exc = excluded_test(run_name(*runs_all[0])); assert all(excluded_test(run_name(*r)) == exc for r in runs_all + refs); G = gt_all(exc)
    P(f'# c3_compare tag={A.tag} {time.strftime("%F %T")} | 블록 state별 {len(DETS) * len(SEEDS)} | DEF c ≥ {C0} | 예산 {BUDGET * 100:.1f}%p Fire·Smoke 각각 | u_d 후보 {U} 기준 seed {USEED} | N {meta["N"]} | Test 제외 {sorted(exc)}')
    P(f'# Val GT Fire/Smoke {sum(1 for b in G["val"].values() for c, _ in b if c == 1)}/{sum(1 for b in G["val"].values() for c, _ in b if c == 0)} | Test {sum(1 for b in G["dtest"].values() for c, _ in b if c == 1)}/{sum(1 for b in G["dtest"].values() for c, _ in b if c == 0)} | FASDD(리맵 후) {sum(1 for b in G["fasdd"].values() for c, _ in b if c == 1)}/{sum(1 for b in G["fasdd"].values() for c, _ in b if c == 0)}')
    settings, results, errors, ud_rows, config, reg = [], [], [], [], {}, []
    UD = {}

    def eval_cond(run_, det, state, seed, cond, S, T, u, t, defres):
        row = dict(run=run_, det=det, state=state, seed=seed, cond=cond, T=T, u_d=u, tau=t, reach=t is not None)
        if t is None: return row
        for key in ('val', 'dtest', 'fasdd', 'p365'):
            sd = S[key]; g = gscore(sd, cond, T, u); keep = g >= t; r = sd.evaluate(keep); d0 = defres[key]
            pre = key; row[f'{pre}_kept'] = r['kept']; row[f'{pre}_FP'] = r['FP']; row[f'{pre}_FP_fire'] = r['FP_fire']; row[f'{pre}_FP_smoke'] = r['FP_smoke']
            row[f'{pre}_FPPI'] = r['FP'] / sd.n_images
            if u is not None: row[f'{pre}_calls'] = int(((sd.c >= C0) & (sd.c < u)).sum()); row[f'{pre}_call_ratio'] = row[f'{pre}_calls'] / max(1, sd.n)
            if key != 'p365':
                for c in (0, 1):
                    nm = CLSN[c]; row[f'{pre}_R_{nm}'] = r[f'TP_{nm}'] / sd.nGT[c]; row[f'{pre}_dR_{nm}_pp'] = (row[f'{pre}_R_{nm}'] - d0[f'TP_{nm}'] / sd.nGT[c]) * 100
                    row[f'{pre}_addFN_{nm}'] = d0[f'TP_{nm}'] - r[f'TP_{nm}']
                row[f'{pre}_addFN_total'] = row[f'{pre}_addFN_fire'] + row[f'{pre}_addFN_smoke']
            if key != 'val':
                row[f'{pre}_alarm'] = r['alarm']; row[f'{pre}_far'] = r['alarm'] / meta['N'][key]
                # DEF 라벨 기준 제거율
                dtp = d0['tp_mask']; dfp = ~dtp; rem = ~keep
                row[f'{pre}_remFP'] = int((rem & dfp).sum()); row[f'{pre}_remTP'] = int((rem & dtp).sum())
                row[f'{pre}_remFP_rate'] = row[f'{pre}_remFP'] / max(1, int(dfp.sum())); row[f'{pre}_remTP_rate'] = row[f'{pre}_remTP'] / max(1, int(dtp.sum()))
                if cond != 'DEF':
                    bins = [(C0, 0.5), (0.5, u if u else 1.01), (u if u else 1.01, 1.01)]
                    for c in (0, 1):
                        for lo, hi in bins:
                            m = (sd.cls == c) & (sd.c >= lo) & (sd.c < hi); nfp, ntp = int((m & dfp).sum()), int((m & dtp).sum())
                            errors.append(dict(run=run_, det=det, state=state, seed=seed, cond=cond, set=key, cls=CLSN[c], c_bin=f'[{lo:.2f},{min(hi, 1.0):.2f})', n_DEF_FP=nfp, n_DEF_TP=ntp,
                                               rem_FP=int((m & dfp & rem).sum()), rem_TP=int((m & dtp & rem).sum())))
                    if key == 'p365':
                        grp = np.array([meta['grp_of_cat'].get(meta['cat_of'].get(f, ''), 'other') for f in sd.files])
                        for gname in meta['scene_groups'] + ['other']:
                            m = grp == gname
                            if m.any(): errors.append(dict(run=run_, det=det, state=state, seed=seed, cond=cond, set='p365', cls='all', c_bin=f'scene:{gname}', n_DEF_FP=int(m.sum()), n_DEF_TP=0, rem_FP=int((m & rem).sum()), rem_TP=0,
                                                           alarm_DEF=int(len(set(sd.files[m]))), alarm=int(len(set(sd.files[m & keep])))))
                if key == 'p365':
                    rf = np.array([f in meta['realfire'] for f in sd.files]); row['p365_alarm_A'] = int(len(set(sd.files[keep & ~rf]))); row['p365_far_A'] = row['p365_alarm_A'] / meta['N']['p365_A']
                    row['p365_FP_A'] = int((keep & ~rf).sum())
        return row

    t_all = time.time()
    for det, state, seed in runs_all + refs:
        run_ = run_name(det, state, seed); t0 = time.time(); is_ref = state == 'g3600'
        rv = g3600_variants(run_) if is_ref else ('in', 'ext'); S = load_run(run_, G, meta, variants=rv)
        val = S['val']; defres = {k: S[k].evaluate(np.ones(S[k].n, dtype=bool)) for k in S}
        # 회귀: DEF 재매칭 = 5장 eval 0.25 summary
        for key, es in (('dtest', 'dfire_test'), ('fasdd', 'fasdd_clean_val_remap')):
            sm = json.load(open(f'{R}/{run_}/eval/{es}/summary.json')); d0 = defres[key]
            ok = (sm['tp_by_class'].get('fire', 0) == d0['TP_fire'] and sm['tp_by_class'].get('smoke', 0) == d0['TP_smoke'] and sm['fp_by_class'].get('fire', 0) == d0['FP_fire'] and sm['fp_by_class'].get('smoke', 0) == d0['FP_smoke'])
            reg.append(dict(run=run_, set=key, ok=ok, tp_fire=d0['TP_fire'], tp_smoke=d0['TP_smoke'], fp_fire=d0['FP_fire'], fp_smoke=d0['FP_smoke'], sm_tp=sm['tp_by_class'], sm_fp=sm['fp_by_class']))
            if not ok: P(f'!! 회귀 불일치 {run_} {key}: 재매칭 TP f/s {d0["TP_fire"]}/{d0["TP_smoke"]} FP {d0["FP_fire"]}/{d0["FP_smoke"]} vs summary {sm["tp_by_class"]} {sm["fp_by_class"]}')
        nF, nS = val.nGT[1], val.nGT[0]; r0F, r0S = defres['val']['TP_fire'] / nF, defres['val']['TP_smoke'] / nS
        needF, needS = math.ceil(nF * (r0F - BUDGET) - 1e-9), math.ceil(nS * (r0S - BUDGET) - 1e-9)
        T = fit_T(val.c, defres['val']['tp_mask'])
        conds = (('DEF', 'D', 'C', 'Vin', 'CVin', 'Vext') if 'in' in rv else ('DEF', 'D', 'Vext')) if is_ref else CONDS
        # u_d 선택(기준 seed)
        for vn in (('in', 'ext') if 'in' in rv else ('ext',)) if is_ref else ('in', 'ext'):
            key = (det, state, vn)
            if seed == USEED or key not in UD:
                if seed != USEED: raise RuntimeError(f'u_d 기준 seed {USEED} 먼저: {key}')
                best = None
                for u in U:
                    g = gscore(val, 'V' + vn, None, u); t, rw = pick_t(val.scan(g), needF, needS, r0F, r0S, nF, nS); calls = int(((val.c >= C0) & (val.c < u)).sum())
                    ud_rows.append(dict(det=det, state=state, variant=vn, seed=seed, u=u, reach=t is not None, t=t, **(rw or {}), calls=calls))
                    if t is None: continue
                    dr = (r0F - rw['TP_fire'] / nF) + (r0S - rw['TP_smoke'] / nS); k = (rw['FP'], dr, calls, u)
                    if best is None or k < best[0]: best = (k, u)
                UD[key] = best[1] if best else None
        for cond in conds:
            vn = 'ext' if 'ext' in cond else ('in' if 'in' in cond else None); u = UD.get((det, state, vn)) if vn else None
            if cond == 'DEF': t, rw = 0.0, defres['val']
            elif vn and u is None: t, rw = None, None
            else: g = gscore(val, cond, T, u); t, rw = pick_t(val.scan(g), needF, needS, r0F, r0S, nF, nS)
            if cond == 'DEF': t = -np.inf
            settings.append(dict(run=run_, det=det, state=state, seed=seed, cond=cond, T=T if cond.startswith('C') else None, u_d=u, t=t, reach=t is not None,
                                 **({f'val_{k}': v for k, v in rw.items() if k != 'tp_mask'} if rw else {}), val_R0_fire=r0F, val_R0_smoke=r0S, needF=needF, needS=needS))
            config[f'{run_}|{cond}'] = dict(T=T if cond.startswith('C') else None, u_d=u, t=None if t is None else float(t))
            results.append(eval_cond(run_, det, state, seed, cond, S, T, u, t, defres))
        P(f'{run_}: T={T:.3f} R0 F/S {r0F:.4f}/{r0S:.4f} need {needF}/{needS} | u_d in/ext {UD.get((det, state, "in"))}/{UD.get((det, state, "ext"))} | t ' +
          ' '.join(f'{c}={(config[f"{run_}|{c}"]["t"] if config[f"{run_}|{c}"]["t"] is not None else "NA")}' for c in conds if c != 'DEF').replace('inf', 'inf') + f' | {time.time() - t0:.0f}s')
    D = pd.DataFrame(results); SETT = pd.DataFrame(settings); ERR = pd.DataFrame(errors); UDF = pd.DataFrame(ud_rows); REG = pd.DataFrame(reg)
    D.to_csv(f'{OUT}/C3_05_results_by_seed_{A.tag}.csv', index=False); SETT.to_csv(f'{OUT}/C3_03_val_settings_{A.tag}.csv', index=False); ERR.to_csv(f'{OUT}/C3_07_error_analysis_{A.tag}.csv', index=False)
    UDF.to_csv(f'{OUT}/c3_ud_search_{A.tag}.csv', index=False); REG.to_csv(f'{OUT}/c3_regression_{A.tag}.csv', index=False)
    json.dump(dict(tag=A.tag, frozen_at=time.strftime('%FT%T'), selection_set='D-Fire Validation only (A5000 _a5k)', DEF='c >= 0.25', budget_pp=BUDGET * 100, u_candidates=list(U), u_seed=USEED, iou=IOU,
                   rule_t='예산 통과 → Val FP 최소 → ΔR합 최소 → 낮은 t', rule_u='예산 통과 → Val FP 최소 → ΔR합 최소 → 호출 수 최소 → 낮은 u', T_method='temperature scaling, Val DEF TP/FP, BCE 최소화, eps 1e-6',
                   u_d={f'{k[0]}|{k[1]}|{k[2]}': v for k, v in UD.items()}, per_run_cond=config), open(f'{OUT}/C3_04_final_config_{A.tag}.json', 'w'), indent=1, ensure_ascii=False)
    P(f'rows {len(D)} | reach=False {int((~D.reach).sum())} | 회귀 불일치 {int((~REG.ok).sum())}/{len(REG)} | {time.time() - t_all:.0f}s')
    # C3_01 registry · C3_02 manifest
    regs, mans = [], []
    for det, state, seed in runs_all + refs:
        run_ = run_name(det, state, seed); vs = (['V_in', 'V_ext3600to8000'] if 'in' in g3600_variants(run_) else ['V_ext3600to8000']) if state == 'g3600' else ['V_in', 'V_ext']
        regs.append(dict(run=run_, det=det, state=state, seed=seed, detector_ckpt=f'{R}/{run_}/weights/best.pt', detector_md5=md5(f'{R}/{run_}/weights/best.pt'),
                         **{f'{v}_ckpt': f'{V2}/{run_}/{v}.pt' for v in vs}, **{f'{v}_md5': md5(f'{V2}/{run_}/{v}.pt') for v in vs}, cache_dir=f'{R}/{run_}/eval/', scores_dir=f'{V2}/{run_}/'))
        bc = json.load(open(f'{V2}/{run_}/build_counts.json'))['counts']
        for v in vs:
            s = json.load(open(f'{V2}/{run_}/{v}_summary.json'))
            mans.append(dict(run=run_, det=det, state=state, seed=seed, verifier=v, neg_source='D-Fire Train FP' if v == 'V_in' else ('g10000[:8000] 검출' if v == 'V_ext' else 'g10000[3600:8000] 검출'),
                             pos_TP_fire=bc.get('train|dfire|TP|Fire'), pos_TP_smoke=bc.get('train|dfire|TP|Smoke'),
                             neg_fire=bc.get('train|dfire|FP|Fire') if v == 'V_in' else s['n4_smokeFP_smokeTP_fireFP_fireTP'][2], neg_smoke=bc.get('train|dfire|FP|Smoke') if v == 'V_in' else s['n4_smokeFP_smokeTP_fireFP_fireTP'][0],
                             n_train=s['n_train'], n4=s['n4_smokeFP_smokeTP_fireFP_fireTP'], sampling=s['sampling'], n_val=s['n_val'], n_val_pos=s['n_val_pos'], best_epoch=s['best_epoch'], epochs_run=s['epochs_run'], best_val_loss=s['best_val_loss'],
                             steps_per_epoch=math.ceil(s['n_train'] / 32), total_steps=math.ceil(s['n_train'] / 32) * s['epochs_run'], hp=json.dumps(s['hp'], ensure_ascii=False), n_params=s['n_params'], init=s['init_weights'], device=s['device'], date=s['date']))
    pd.DataFrame(regs).to_csv(f'{OUT}/C3_01_model_registry_{A.tag}.csv', index=False); pd.DataFrame(mans).to_csv(f'{OUT}/C3_02_training_manifest_{A.tag}.csv', index=False)

    # ---------------- 대비 ----------------
    def lf(a, n): return math.log((a + 0.5) / (n + 1)) if a == 0 else math.log(a / n)
    def con(sub, ca, cb, col, n=None):
        d = []
        for (det, seed), g in sub.groupby(['det', 'seed']):
            a, b = g[g.cond == ca], g[g.cond == cb]
            if len(a) == 1 and len(b) == 1 and a.reach.iloc[0] and b.reach.iloc[0]:
                x, y = a[col].iloc[0], b[col].iloc[0]; d.append(lf(x, n) - lf(y, n) if n else math.log((x + 0.5) / (y + 0.5)))
        if len(d) < 2: return None
        d = np.array(d); mn = d.mean(); h = stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)); lo, hi = mn - h, mn + h
        return dict(n=len(d), ln=mn, pct=(math.exp(mn) - 1) * 100, lo=(math.exp(lo) - 1) * 100, hi=(math.exp(hi) - 1) * 100, verdict='동등' if (lo >= -MARGIN and hi <= MARGIN) else '차이' if (lo > 0 or hi < 0) else '미결',
                    n_neg=int((d < 0).sum()), n_pos=int((d > 0).sum()), by=' '.join(f'{(math.exp(x) - 1) * 100:+.0f}' for x in d), d=d)
    PAIRS = [('P1 D − DEF', 'D', 'DEF'), ('P2 C − D', 'C', 'D'), ('P3 V-in − D', 'Vin', 'D'), ('P4 C+V-in − D', 'CVin', 'D'), ('P5 V-ext − D', 'Vext', 'D'), ('P6 C+V-ext − D', 'CVext', 'D'), ('P7 V-ext − V-in', 'Vext', 'Vin'), ('P8 C+V-ext − V-ext', 'CVext', 'Vext')]
    crow = []; p5 = {}
    for state in STATES:
        sub = D[D.state == state]
        for metric, suf, nfn, registered in (('이미지 오경보율', 'alarm', lambda k: meta['N'][k], True), ('박스 FP (기술 통계)', 'FP', lambda k: None, False), ('이미지 오경보율 FAR_A (민감도, Places365만)', 'alarm_A', lambda k: meta['N']['p365_A'], False)):
            P(f'\n== [{state}] 대비 — {metric} (블록 = detector×seed {len(DETS) * len(SEEDS)}; 주 = Places365 exVolc, 확인 = FASDD-UAV·D-Fire Test 같은 부호 과반)')
            for name, a, b in PAIRS:
                c0 = con(sub, a, b, f'p365_{suf}', nfn('p365'))
                if c0 is None: P(f'{name}: 블록 부족'); continue
                ex = []
                if suf != 'alarm_A':
                    for pb in ('fasdd', 'dtest'):
                        c = con(sub, a, b, f'{pb}_{suf}', nfn(pb))
                        if c: same = c['n_neg'] if c0['pct'] < 0 else c['n_pos']; ex.append(f"{LBL[pb]} {c['pct']:+.1f}% [{c['lo']:+.1f}, {c['hi']:+.1f}] {c['verdict']} (같은 부호 {same}/{c['n']})"); crow.append(dict(state=state, contrast=name, metric=suf, probe=pb, registered=registered, **{k: v for k, v in c.items() if k != 'd'}))
                sign = '감소' if c0['pct'] < 0 else '증가'; P(f"{name}: Places365 {c0['pct']:+.1f}% [{c0['lo']:+.1f}, {c0['hi']:+.1f}] {c0['verdict']} ({sign} {c0['n_neg'] if c0['pct'] < 0 else c0['n_pos']}/{c0['n']}; {c0['by']}) || " + ' · '.join(ex))
                crow.append(dict(state=state, contrast=name, metric=suf, probe='p365', registered=registered, **{k: v for k, v in c0.items() if k != 'd'}))
                if suf == 'alarm' and name.startswith('P5'): p5[state] = c0['d']
    if len(p5) == 2 and len(p5['base']) == len(p5['hn3600']):
        dd = p5['hn3600'] - p5['base']; P(f'\n== 상태 간 V-ext 이득(기술 통계, 탐색적): ln비 차이 HN3600 − Base 평균 {(math.exp(dd.mean()) - 1) * 100:+.1f}%, 범위 [{(math.exp(dd.min()) - 1) * 100:+.1f}, {(math.exp(dd.max()) - 1) * 100:+.1f}] (블록 쌍 {len(dd)})')
    g = D[D.state == 'g3600']
    if len(g):
        c = con(g, 'Vext', 'D', 'p365_alarm', meta['N']['p365']); P(f'\n== [g3600 참고, 판정 안 함] V-ext3600to8000 − D: Places365 {c["pct"]:+.1f}% [{c["lo"]:+.1f}, {c["hi"]:+.1f}] ({c["by"]})' if c else '== g3600 참고: 블록 부족')
        if (g.cond == 'Vin').any():   # 문서 65: g3600 V-in 등록 대비 P1~P4, 참고 P5·P7
            P(f'\n== [g3600] 대비 — 이미지 오경보율 (문서 65 등록: P1~P4 판정, P5·P7 참고; 블록 6)')
            for name, a, b, reg in (('P1 D − DEF', 'D', 'DEF', True), ('P2 C − D', 'C', 'D', True), ('P3 V-in − D', 'Vin', 'D', True), ('P4 C+V-in − D', 'CVin', 'D', True), ('P5 V-ext3600to8000 − D (참고)', 'Vext', 'D', False), ('P7 V-ext3600to8000 − V-in (참고)', 'Vext', 'Vin', False)):
                c0 = con(g, a, b, 'p365_alarm', meta['N']['p365']); ca = con(g, a, b, 'p365_alarm_A', meta['N']['p365_A'])
                if c0 is None: P(f'{name}: 블록 부족'); continue
                ex = []
                for pb in ('fasdd', 'dtest'):
                    c = con(g, a, b, f'{pb}_alarm', meta['N'][pb])
                    if c: same = c['n_neg'] if c0['pct'] < 0 else c['n_pos']; ex.append(f"{LBL[pb]} {c['pct']:+.1f}% [{c['lo']:+.1f}, {c['hi']:+.1f}] {c['verdict']} (같은 부호 {same}/{c['n']})"); crow.append(dict(state='g3600', contrast=name, metric='alarm', probe=pb, registered=reg, **{k: v for k, v in c.items() if k != 'd'}))
                P(f"{name}: Places365 {c0['pct']:+.1f}% [{c0['lo']:+.1f}, {c0['hi']:+.1f}] {c0['verdict']} ({'감소' if c0['pct'] < 0 else '증가'} {c0['n_neg'] if c0['pct'] < 0 else c0['n_pos']}/{c0['n']}; {c0['by']}) | FAR_A {ca['verdict'] if ca else '-'} || " + ' · '.join(ex))
                crow.append(dict(state='g3600', contrast=name, metric='alarm', probe='p365', registered=reg, **{k: v for k, v in c0.items() if k != 'd'}))
                if ca: crow.append(dict(state='g3600', contrast=name, metric='alarm_A', probe='p365', registered=False, **{k: v for k, v in ca.items() if k != 'd'}))
            # C3-15 상태 간 P3(V-in − D) 나란히 (기술 통계)
            p3 = {}
            for st in list(STATES) + ['g3600']:
                c = con(D[D.state == st], 'Vin', 'D', 'p365_alarm', meta['N']['p365'])
                if c: p3[st] = c
            P('== 상태 간 P3 V-in − D (기술 통계, C3-15): ' + ' | '.join(f"{st} {c['pct']:+.1f}% [{c['lo']:+.1f}, {c['hi']:+.1f}] {c['verdict']}" for st, c in p3.items()))
    pd.DataFrame(crow).to_csv(f'{OUT}/C3_06_paired_comparison_{A.tag}.csv', index=False)
    # 교수 11.2 추가 개선율 G_ext|D (박스 FP, 블록별·셋별, 기술 통계)
    P('\n== G_ext|D = (FP_D − FP_V-ext)/FP_D ×100 (박스 FP, 기술 통계)')
    for state in STATES:
        for pb in ('p365', 'fasdd', 'dtest'):
            vals = []
            for (det, seed), gg in D[D.state == state].groupby(['det', 'seed']):
                a, b = gg[gg.cond == 'D'], gg[gg.cond == 'Vext']
                if len(a) == 1 and len(b) == 1 and a.reach.iloc[0] and b.reach.iloc[0]: vals.append((a[f'{pb}_FP'].iloc[0] - b[f'{pb}_FP'].iloc[0]) / max(1, a[f'{pb}_FP'].iloc[0]) * 100)
            if vals: P(f'[{state}] {LBL[pb]}: 평균 {np.mean(vals):+.1f}% 범위 [{min(vals):+.1f}, {max(vals):+.1f}] ({" ".join(f"{v:+.0f}" for v in vals)})')
    # 조건별 평균
    P('\n== 조건별 평균 (state·detector별 3블록; Recall 비율, dR %p, FN·FP 개수, FPPI, 호출 비율)')
    cols = ['tau', 'val_dR_fire_pp', 'val_dR_smoke_pp', 'p365_far', 'p365_far_A', 'p365_FP', 'p365_FPPI', 'p365_remFP_rate', 'fasdd_far', 'fasdd_FP', 'fasdd_FPPI', 'fasdd_R_fire', 'fasdd_R_smoke', 'fasdd_addFN_total', 'fasdd_remFP_rate', 'fasdd_remTP_rate',
            'dtest_far', 'dtest_FP', 'dtest_FPPI', 'dtest_R_fire', 'dtest_R_smoke', 'dtest_addFN_total', 'dtest_remFP_rate', 'dtest_remTP_rate', 'val_call_ratio']
    for state in list(STATES) + ['g3600']:
        for det in DETS:
            P(f'-- {state} {det}')
            for cond in CONDS:
                gg = D[(D.state == state) & (D.det == det) & (D.cond == cond) & D.reach]
                if len(gg): P(f'{CNAME[cond]:8s} n={len(gg)} ' + ' '.join(f'{c}={gg[c].mean():.4g}' for c in cols if c in gg and gg[c].notna().any()))
    P('\n== run 별')
    for r in D.sort_values(['state', 'det', 'seed', 'cond']).itertuples():
        if not r.reach: P(f'{r.run} {r.cond}: 예산 내 문턱 없음'); continue
        P(f'{r.run:30s} {CNAME[r.cond]:8s} u {r.u_d if r.u_d is not None else "-":>4} t {r.tau:.3f} | Val dR F/S {r.val_dR_fire_pp:+.2f}/{r.val_dR_smoke_pp:+.2f}pp | FAR% P365 {r.p365_far * 100:.2f} (A {r.p365_far_A * 100:.2f}) FASDD {r.fasdd_far * 100:.2f} Test {r.dtest_far * 100:.2f} | '
          f'boxFP {r.p365_FP}/{r.fasdd_FP}/{r.dtest_FP} | R FASDD f/s {r.fasdd_R_fire:.3f}/{r.fasdd_R_smoke:.3f} Test {r.dtest_R_fire:.3f}/{r.dtest_R_smoke:.3f} | addFN FASDD {r.fasdd_addFN_total} Test {r.dtest_addFN_total} | remFP/remTP% FASDD {r.fasdd_remFP_rate * 100:.0f}/{r.fasdd_remTP_rate * 100:.0f} Test {r.dtest_remFP_rate * 100:.0f}/{r.dtest_remTP_rate * 100:.0f}')
    P('\n== u_d 탐색 (기준 seed)')
    for r in UDF.itertuples(): P(f'{r.det} {r.state} {r.variant} u={r.u}: reach {r.reach} t {r.t} FP {getattr(r, "FP", None)} TP f/s {getattr(r, "TP_fire", None)}/{getattr(r, "TP_smoke", None)} calls {r.calls}')
    open(f'{OUT}/c3_report_{A.tag}.txt', 'w').write('\n'.join(lines) + '\n')


def check(A):
    meta = load_meta(); print('N', meta['N'], 'realfire', len(meta['realfire']), 'exVolc 안', len(meta['realfire'] - meta['volc']))
    runs_all = [(d, st, sd) for st in STATES for d in DETS for sd in SEEDS]; refs = [(d, 'g3600', sd) for d in DETS for sd in REF_SEEDS]
    exc = excluded_test(run_name(*runs_all[0])); print('Test 제외', sorted(exc), '동일:', all(excluded_test(run_name(*r)) == exc for r in runs_all + refs))
    G = gt_all(exc)
    for key, g in G.items(): print(key, 'images', len(g), 'GT fire/smoke', sum(1 for b in g.values() for c, _ in b if c == 1), sum(1 for b in g.values() for c, _ in b if c == 0), '무GT 이미지', sum(1 for b in g.values() if not b))
    bad = 0
    for det, state, seed in (runs_all[:1] if A.one else runs_all + refs):
        run_ = run_name(det, state, seed); t0 = time.time(); is_ref = state == 'g3600'
        S = load_run(run_, G, meta, variants=g3600_variants(run_) if is_ref else ('in', 'ext'))
        out = [run_, {k: S[k].n for k in S}]
        for key, es in (('dtest', 'dfire_test'), ('fasdd', 'fasdd_clean_val_remap')):
            sm = json.load(open(f'{R}/{run_}/eval/{es}/summary.json')); d0 = S[key].evaluate(np.ones(S[key].n, dtype=bool))
            ok = (sm['tp_by_class'].get('fire', 0) == d0['TP_fire'] and sm['tp_by_class'].get('smoke', 0) == d0['TP_smoke'] and sm['fp_by_class'].get('fire', 0) == d0['FP_fire'] and sm['fp_by_class'].get('smoke', 0) == d0['FP_smoke'])
            bad += not ok; out.append(f'{key} DEF 회귀 {"OK" if ok else "FAIL"} tp f/s {d0["TP_fire"]}/{d0["TP_smoke"]} fp {d0["FP_fire"]}/{d0["FP_smoke"]} vs {sm["tp_by_class"]} {sm["fp_by_class"]}')
        # 캐시 is_tp(0.10 매칭) 와 재매칭(0.25) 차이 수 — 정보
        vd = S['val']; d0 = vd.evaluate(np.ones(vd.n, dtype=bool)); out.append(f'val DEF 재매칭 TP f/s {d0["TP_fire"]}/{d0["TP_smoke"]} FP {d0["FP"]} | 캐시 is_tp(c≥0.25) {int(vd.df.is_tp.sum())} 차이 {int((d0["tp_mask"] != vd.df.is_tp.values).sum())}건')
        if not is_ref:
            t1 = time.time(); rec = vd.scan(gscore(vd, 'D')); out.append(f'D scan 후보 {len(rec)} {time.time() - t1:.1f}s; Vext scan 후보 {len(vd.scan(gscore(vd, "Vext", None, 0.5)))} | p365 alarm⊆DEF alarm: 자명(제거만)')
        out.append(f'{time.time() - t0:.0f}s'); print(*out, flush=True)
    print('회귀 불일치', bad)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['check', 'run']); ap.add_argument('--tag', default=time.strftime('%y%m%d')); ap.add_argument('--one', action='store_true')
    ap.add_argument('--seeds', default='3,4,5', help='Base·HN3600 상태 seed (문서 66: 3,4,5,6,7 = 블록 10)'); A = ap.parse_args(); SEEDS = tuple(int(x) for x in A.seeds.split(','))
    dict(check=check, run=run)[A.cmd](A)
