#!/usr/bin/env python
"""verifier v2 — 재표적 (문서 43 §C, 비정본·탐색). 지시서 7~10장 정본(runs/verify7, final_config_0927_v1.json)은 건드리지 않고 runs/verify_v2/ 에만 쓴다.

  build : detector run 하나의 검출(eval_harness conf 0.10 캐시: dfire_train_c10 / dfire_val_c10 / gpool_g10000_c10)을 2.0× crop(224, 7장 기하 그대로)으로 저장 + manifest
  train : 변형 ext(음성 = g10000 앞 8,000장에서 낸 검출) / in(음성 = D-Fire Train FP 4유형 전부). 양성 = D-Fire Train TP. 검증 = D-Fire Val TP + (ext: g10000 뒤 2,000장 검출 / in: D-Fire Val FP)
          Q* 설정 그대로: MobileNetV3-Small, crop 2.0×, Masked-context, 224/bs 32/AdamW 1e-4/50 ep/patience 10/ImageNet-1K init/증강 없음/평균 BCE/wd 0, seed = detector seed, deterministic
          표본 가중 = pred_class × label 4그룹 1/n_g (어느 그룹이 20개 미만이면 label 2그룹 — summary 에 기록)
  score : 평가 캐시(conf 0.10)의 모든 검출에 v 를 매겨 저장 (dfire_val_c10, dfire_test_c10, fasdd_clean_val_remap_c10, places365_c10, skyfinder600v2_c10, gprobe3000_c10)
  eval  : s = c × v 로 재점수화 → 고정 recall(R_ref) 문턱 → 무화재 이미지 오경보율. recall = "같은 클래스·IoU ≥ 0.5 인 검출 중 최대 s 가 문턱 이상인 GT 비율"(D-Fire Val),
          verifier 없는 기준(s = c)도 같은 정의로 계산해 detector-seed 블록 짝 비교(K5·K6·K7, 90% CI, ±15% 동등).
사용: python scripts/verify_v2/v2.py build --run waam_dfireF1_s3_a5k
      python scripts/verify_v2/v2.py train --run <run> --variant ext --device cuda:0
      python scripts/verify_v2/v2.py score --run <run> --variant ext --device cuda:0
      python scripts/verify_v2/v2.py eval  --tag 261003"""
import argparse, json, math, os, random, re, sys, time
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'verify7'))
from common import crop_geom, make_crop, to_input, build_model, count_params

R = 'runs/detect/runs'; V2 = 'runs/verify_v2'; RATIO = 2.0; COND = 'masked'; BACKBONE = 'mnv3s'; CMIN = 0.10
CLS = {0: 'Smoke', 1: 'Fire'}
SCORE_SETS = ['dfire_val_c10', 'dfire_test_c10', 'fasdd_clean_val_remap_c10', 'places365_c10', 'skyfinder600v2_c10', 'gprobe3000_c10']
BASE_SEEDS = (0, 3, 4, 5, 6, 7); MARGIN = math.log(1.15)
PCOLS = ['image_path', 'image_file', 'row_type', 'pred_idx', 'pred_cls', 'pred_conf', 'pred_x1', 'pred_y1', 'pred_x2', 'pred_y2', 'is_tp', 'is_fp']

def preds(run, es):
    p = pd.read_parquet(f'{R}/{run}/eval/{es}/per_box.parquet', columns=PCOLS); p = p[(p.row_type == 'pred') & (p.pred_conf >= CMIN)].reset_index(drop=True)
    p['pred_idx'] = p.pred_idx.astype(int); p['pred_cls'] = p.pred_cls.astype(int); return p
def seed_of(run): return int(re.search(r'_s(\d+)_a5k$', run).group(1))

# ---------------- build ----------------
def _crop_image(args):
    path, items, out_dir = args; img = cv2.imread(path); rows = []
    if img is None: return [(i, None, None) for i, *_ in items]
    H, W = img.shape[:2]
    for cid, box in items:
        g = crop_geom(box, RATIO, W, H); cp = f'{out_dir}/{cid}.jpg'; cv2.imwrite(cp, make_crop(img, g['after']), [cv2.IMWRITE_JPEG_QUALITY, 95]); rows.append((cid, cp, json.dumps([round(float(v), 3) for v in g['resized']])))
    return rows
def build(A):
    from multiprocessing import Pool
    out = f'{V2}/{A.run}'; mf = f'{out}/crop_manifest.csv'
    if os.path.exists(mf): print('exists', mf); return
    vtr = set(os.path.basename(l.strip()) for l in open('data/lists/g10000_vtrain.txt')); vva = set(os.path.basename(l.strip()) for l in open('data/lists/g10000_vval.txt'))
    parts = []
    for es, src in (('dfire_train_c10', 'dfire'), ('dfire_val_c10', 'dfire'), ('gpool_g10000_c10', 'gpool')):
        p = preds(A.run, es); p['es'] = es; p['source'] = src
        if src == 'dfire':
            p['split'] = 'train' if es == 'dfire_train_c10' else 'val'; p['kind'] = np.where(p.is_tp, 'TP', 'FP'); p['label'] = p.is_tp.astype(int)
        else:
            p['split'] = np.where(p.image_file.isin(vtr), 'train', np.where(p.image_file.isin(vva), 'val', '')); assert (p.split != '').all(); p['kind'] = 'EXT'; p['label'] = 0
        parts.append(p)
    M = pd.concat(parts, ignore_index=True); M['crop_id'] = M.es + '__' + M.image_file.str.rsplit('.', n=1).str[0] + '__d' + M.pred_idx.map('{:03d}'.format); assert M.crop_id.is_unique
    jobs = []
    for (es, path), g in M.groupby(['es', 'image_path'], sort=False):
        d = f'{out}/crops/{es}'; os.makedirs(d, exist_ok=True); jobs.append((path, [(r.crop_id, [r.pred_x1, r.pred_y1, r.pred_x2, r.pred_y2]) for r in g.itertuples()], d))
    t0 = time.time()
    with Pool(A.workers) as pool: res = [x for rows in pool.imap_unordered(_crop_image, jobs, chunksize=32) for x in rows]
    cm = pd.DataFrame(res, columns=['crop_id', 'crop_path', 'bhat']); assert cm.crop_path.notna().all(), 'decode fail'
    M = M.merge(cm, on='crop_id'); M['pred_class'] = M.pred_cls.map(CLS); M.to_csv(mf, index=False)
    cnt = M.groupby(['split', 'source', 'kind', 'pred_class']).size().to_dict()
    json.dump(dict(run=A.run, date=time.strftime('%F %T'), n=len(M), counts={'|'.join(k): int(v) for k, v in cnt.items()}, ratio=RATIO, cmin=CMIN, sec=round(time.time() - t0)), open(f'{out}/build_counts.json', 'w'), indent=1)
    print(f'{A.run}: crops {len(M)} | {M.groupby(["split","source","kind"]).size().to_dict()} | {time.time()-t0:.0f}s -> {mf}')

# ---------------- train ----------------
class DS(torch.utils.data.Dataset):
    def __init__(self, df): self.p = df.crop_path.values; self.b = [json.loads(b) for b in df.bhat]; self.y = df.label.values.astype(np.float32)
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        img = cv2.imread(self.p[i])
        if img is None: raise FileNotFoundError(self.p[i])
        return to_input(img, self.b[i], COND), self.y[i]
def pick(M, variant, split, neg_list=None):
    m = M[M.split == split]; neg = m[m.kind == 'EXT'] if variant == 'ext' else m[m.kind == 'FP']
    if neg_list and split == 'train':   # 문서 44 §C: 외부 음성을 리스트(basename)의 이미지에서 난 검출로 제한 (검증 음성은 그대로 vval)
        keep = set(os.path.basename(l.strip()) for l in open(neg_list) if l.strip()); neg = neg[neg.image_file.isin(keep)]
    return pd.concat([m[m.kind == 'TP'], neg], ignore_index=True)
def train(A):
    out = f'{V2}/{A.run}'; tag = A.tag or A.variant; stem = f'{out}/V_{tag}'
    if os.path.exists(stem + '_summary.json'): print('exists', stem); return
    seed = seed_of(A.run); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    M = pd.read_csv(f'{out}/crop_manifest.csv'); tr, va = pick(M, A.variant, 'train', A.neg_list), pick(M, A.variant, 'val')
    assert not tr.crop_path.str.contains('places365|dfire_test|fasdd|skyfinder|gprobe').any()
    g4 = (tr.pred_cls.values * 2 + tr.label.values).astype(int); n4 = np.bincount(g4, minlength=4); mode = '4group' if (n4 >= 20).all() else '2group'
    g = g4 if mode == '4group' else tr.label.values.astype(int); n_g = np.bincount(g); w = (1.0 / n_g)[g]
    gen = torch.Generator().manual_seed(seed)
    sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(tr), replacement=True, generator=gen)
    def wif(wid): s = seed * 1000 + wid; np.random.seed(s); random.seed(s)
    dl_tr = torch.utils.data.DataLoader(DS(tr), batch_size=32, sampler=sampler, num_workers=A.workers, worker_init_fn=wif, generator=gen, pin_memory=True)
    dl_va = torch.utils.data.DataLoader(DS(va), batch_size=64, shuffle=False, num_workers=A.workers, pin_memory=True)
    dev = torch.device(A.device); net, winit = build_model(BACKBONE); net.to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.0); crit = nn.BCEWithLogitsLoss()
    print(f'{A.run} V_{tag}: train {len(tr)} (smoke FP/TP, fire FP/TP = {n4.tolist()}, {mode}) val {len(va)} (pos {int(va.label.sum())}) | {dev}', flush=True)
    best, best_ep, bad, log = float('inf'), -1, 0, []
    for ep in range(50):
        net.train(); t0 = time.time(); tl = 0.0
        for x, y in dl_tr:
            x, y = x.to(dev), y.to(dev); opt.zero_grad(set_to_none=True); l = crit(net(x).squeeze(1), y); l.backward(); opt.step(); tl += l.item()
        net.eval(); vl = 0.0; n = 0; corr = 0
        with torch.no_grad():
            for x, y in dl_va:
                o = net(x.to(dev)).squeeze(1); y = y.to(dev); vl += crit(o, y).item() * len(y); n += len(y); corr += ((o > 0).float() == y).sum().item()
        vl /= max(1, n); log.append(dict(epoch=ep, train_loss=tl / max(1, len(dl_tr)), val_loss=vl, val_acc=corr / max(1, n), sec=round(time.time() - t0, 1))); print(log[-1], flush=True)
        if vl < best: best, best_ep, bad = vl, ep, 0; torch.save(dict(state=net.state_dict(), backbone=BACKBONE, ratio=RATIO, cond=COND, run=A.run, variant=A.variant, tag=tag, epoch=ep, val_loss=vl), stem + '.pt')
        else: bad += 1
        if bad >= 10: break
    pd.DataFrame(log).to_csv(stem + '_log.csv', index=False)
    json.dump(dict(run=A.run, variant=A.variant, tag=tag, neg_list=A.neg_list, seed=seed, device=str(dev), n_train=len(tr), n4_smokeFP_smokeTP_fireFP_fireTP=n4.tolist(), sampling=mode, n_val=len(va), n_val_pos=int(va.label.sum()),
                   best_epoch=best_ep, best_val_loss=best, epochs_run=len(log), n_params=count_params(net), init_weights=winit, date=time.strftime('%F %T'),
                   hp=dict(backbone=BACKBONE, ratio=RATIO, cond=COND, imgsz=224, bs=32, opt='AdamW', lr=1e-4, wd=0, epochs=50, patience=10, aug='none', loss='BCEWithLogits(mean)')), open(stem + '_summary.json', 'w'), indent=1)
    print(f'best ep {best_ep} val_loss {best:.5f} -> {stem}.pt')

# ---------------- score ----------------
class PredDS(torch.utils.data.Dataset):
    def __init__(self, p): self.p = p; self.last = (None, None)
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        r = self.p.iloc[i]
        if self.last[0] != r.image_path: self.last = (r.image_path, cv2.imread(r.image_path))
        img = self.last[1]
        if img is None: return torch.zeros(3, 224, 224), -1
        H, W = img.shape[:2]; g = crop_geom([r.pred_x1, r.pred_y1, r.pred_x2, r.pred_y2], RATIO, W, H)
        return to_input(make_crop(img, g['after']), g['resized'], COND), i
def score(A):
    out = f'{V2}/{A.run}'; tag = A.tag or A.variant; ck = torch.load(f'{out}/V_{tag}.pt', map_location='cpu', weights_only=False); dev = torch.device(A.device)
    net, _ = build_model(BACKBONE); net.load_state_dict(ck['state']); net.to(dev).eval()
    for es in SCORE_SETS:
        dst = f'{out}/scores_{tag}_{es}.parquet'
        if os.path.exists(dst) or not os.path.exists(f'{R}/{A.run}/eval/{es}/summary.json'): continue
        p = preds(A.run, es).sort_values(['image_path', 'pred_idx']).reset_index(drop=True); v = np.full(len(p), np.nan)
        dl = torch.utils.data.DataLoader(PredDS(p), batch_size=128, shuffle=False, num_workers=A.workers)
        with torch.no_grad():
            for x, idx in dl:
                o = torch.sigmoid(net(x.to(dev)).squeeze(1)).cpu().numpy(); ok = idx.numpy() >= 0; v[idx.numpy()[ok]] = o[ok]
        p['v'] = v; p.drop(columns=['row_type']).to_parquet(dst); print(f'{A.run} V_{tag} {es}: preds {len(p)} v mean {np.nanmean(v):.3f} nan {int(np.isnan(v).sum())}', flush=True)

# ---------------- eval ----------------
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)
_GT = {}
def val_gt():
    if _GT: return _GT
    from PIL import Image
    d = 'data/dfire_g2_val_dir'
    for f in sorted(os.listdir(f'{d}/images')):
        lp = f'{d}/labels/' + f.rsplit('.', 1)[0] + '.txt'; boxes = []
        if os.path.exists(lp) and open(lp).read().strip():
            with Image.open(f'{d}/images/{f}') as im: W, H = im.size
            for ln in open(lp):
                q = ln.split()
                if len(q) >= 5:
                    c, cx, cy, w, h = int(float(q[0])), *map(float, q[1:5]); boxes.append((c, [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]))
        _GT[f] = boxes
    return _GT
def gt_scores(p, s):
    """GT 별 max s (같은 클래스·IoU≥0.5). 반환: 배열(GT 수), 클래스 배열"""
    G = val_gt(); by = {k: g for k, g in p.assign(s=s).groupby('image_file')}; S = []; C = []
    for f, boxes in G.items():
        g = by.get(f)
        for c, b in boxes:
            m = -1.0
            if g is not None:
                for r in g[g.pred_cls == c].itertuples():
                    if r.s > m and iou([r.pred_x1, r.pred_y1, r.pred_x2, r.pred_y2], b) >= 0.5: m = r.s
            S.append(m); C.append(c)
    return np.array(S), np.array(C)
def evaluate(A):
    from scipy import stats
    out = 'runs/analysis_43'; os.makedirs(out, exist_ok=True); lines = []
    def P(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)
    cats = [l.split()[0][3:] for l in open('data/places365/meta/categories_places365.txt')]; volc = {l.split()[0] for l in open('data/places365/meta/places365_val.txt') if cats[int(l.split()[1])] == 'volcano'}
    N = dict(p365ex=36500 - len(volc), fasdd=3995, dtest=2005, sky=sum(1 for l in open('data/lists/skyfinder_probe600v2.txt') if l.strip()), coco=3000)
    def lbl_empty(pth): lp = pth.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'; return (not os.path.exists(lp)) or not open(lp).read().strip()
    DTNEG = set(os.path.basename(l.strip()) for l in open('data/lists/dfire_g2_test.txt') if l.strip() and lbl_empty(l.strip())); assert len(DTNEG) == N['dtest']
    nGT = sum(len(b) for b in val_gt().values())
    RREF = {}
    for det in ('waam', 'v8n'):
        rr = []
        for sd in BASE_SEEDS:
            v = pd.read_parquet(f'{R}/{det}_dfireF1_s{sd}_a5k/eval/dfire_val_c10/per_box.parquet', columns=['row_type', 'pred_conf', 'is_tp', 'is_fn']); rr.append(float(((v.row_type == 'pred') & v.is_tp & (v.pred_conf >= 0.25)).sum()) / float(v.is_tp.sum() + v.is_fn.sum()))
        RREF[det] = float(np.mean(rr))
    P(f'# v2 eval tag={A.tag} {time.strftime("%F %T")} | R_ref {RREF} (far_rescore 와 동일 정의) | Val nGT {nGT} | N {N}')
    rows = []
    for d in sorted(os.listdir(V2)):
        m = re.match(r'(waam|v8n)_dfireF1(.*)_s(\d+)_a5k$', d)
        if not m: continue
        det, base, seed = m.group(1), m.group(2) or 'base', int(m.group(3))
        tags = sorted(set(re.match(r'scores_(.+)_dfire_val_c10\.parquet$', f).group(1) for f in os.listdir(f'{V2}/{d}') if re.match(r'scores_(.+)_dfire_val_c10\.parquet$', f)))
        for variant in tags:
            f = lambda es: f'{V2}/{d}/scores_{variant}_{es}.parquet'
            if not all(os.path.exists(f(es)) for es in SCORE_SETS[:4]): continue
            val = pd.read_parquet(f('dfire_val_c10')); k = math.ceil(RREF[det] * nGT)
            for mode in ('none', variant):
                sv = val.pred_conf.values if mode == 'none' else val.pred_conf.values * val.v.values
                S, C = gt_scores(val, sv); o = np.sort(S)[::-1]; reach = o[k - 1] > 0; tau = float(o[k - 1]) if reach else 0.0
                row = dict(run=d, det=det, base=base, seed=seed, variant=mode, pair=variant, tau=tau, reach=bool(reach), R_val=float((S >= tau).mean()) if reach else float((S > 0).mean()),
                           R_val_fire=float((S[C == 1] >= max(tau, 1e-12)).mean()), R_val_smoke=float((S[C == 0] >= max(tau, 1e-12)).mean()), R_val_tpflag_c025=float((val.is_tp & (val.pred_conf >= 0.25)).sum() / nGT))
                for pb, es in (('p365ex', 'places365_c10'), ('fasdd', 'fasdd_clean_val_remap_c10'), ('dtest', 'dfire_test_c10'), ('sky', 'skyfinder600v2_c10'), ('coco', 'gprobe3000_c10')):
                    if not os.path.exists(f(es)): continue
                    q = pd.read_parquet(f(es)); s = q.pred_conf.values if mode == 'none' else q.pred_conf.values * q.v.values; q = q.assign(s=s)
                    if pb == 'p365ex': q = q[~q.image_file.isin(volc)]
                    if pb == 'fasdd':
                        row['R_fasdd_tpflag'] = float((q.is_tp & (q.s >= tau)).sum()); q = q[q.image_file.str.startswith('neither')]
                    if pb == 'dtest':
                        row['R_test_tpflag'] = float((q.is_tp & (q.s >= tau)).sum()); q = q[q.image_file.isin(DTNEG)]
                    key = 'image_path' if pb == 'sky' else 'image_file'; a = int((q.groupby(key).s.max() >= tau).sum()); row[f'{pb}_alarm'] = a; row[f'{pb}_far'] = a / N[pb]
                rows.append(row)
    D = pd.DataFrame(rows); D.to_csv(f'{out}/v2_runs_{A.tag}.csv', index=False)
    P(f'scored rows {len(D)} | reach=False {int((~D.reach).sum())}')
    def lf(a, n): return math.log((a + 0.5) / (n + 1)) if a == 0 else math.log(a / n)
    def con(sel_a, sel_b, pb):
        d = []
        for (det, seed), g in D.groupby(['det', 'seed']):
            a, b = g[sel_a(g)], g[sel_b(g)]
            if len(a) == 1 and len(b) == 1 and f'{pb}_alarm' in g and not pd.isna(a[f'{pb}_alarm'].iloc[0]): d.append(lf(a[f'{pb}_alarm'].iloc[0], N[pb]) - lf(b[f'{pb}_alarm'].iloc[0], N[pb]))
        if len(d) < 2: return None
        d = np.array(d); mn = d.mean(); h = stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)); lo, hi = mn - h, mn + h
        return dict(n=len(d), ln_ratio=mn, pct=(math.exp(mn) - 1) * 100, lo=(math.exp(lo) - 1) * 100, hi=(math.exp(hi) - 1) * 100, verdict='동등' if (lo >= -MARGIN and hi <= MARGIN) else '차이' if (lo > 0 or hi < 0) else '미결', n_neg=int((d < 0).sum()), by=' '.join(f'{(math.exp(x)-1)*100:+.0f}' for x in d))
    K = [('K5  (Base + V_ext) − Base', lambda g: (g.base == 'base') & (g.variant == 'ext'), lambda g: (g.base == 'base') & (g.variant == 'none') & (g.pair == 'ext')),
         ('K6  (HN3600 + V_ext) − HN3600', lambda g: (g.base == 'n3c3600') & (g.variant == 'ext'), lambda g: (g.base == 'n3c3600') & (g.variant == 'none') & (g.pair == 'ext')),
         ('K7  (Base + V_in) − Base', lambda g: (g.base == 'base') & (g.variant == 'in'), lambda g: (g.base == 'base') & (g.variant == 'none') & (g.pair == 'in')),
         ('K7b (Base + V_ext) − (Base + V_in)', lambda g: (g.base == 'base') & (g.variant == 'ext'), lambda g: (g.base == 'base') & (g.variant == 'in')),
         ('     (HN3600 + V_in) − HN3600', lambda g: (g.base == 'n3c3600') & (g.variant == 'in'), lambda g: (g.base == 'n3c3600') & (g.variant == 'none') & (g.pair == 'in')),
         # 문서 44 §C (10/4 등록): 적층·데이터 효율
         ('K8  (G3600 + V_ext3600to8000) − G3600', lambda g: (g.base == 'nGc3600') & (g.variant == 'ext3600to8000'), lambda g: (g.base == 'nGc3600') & (g.variant == 'none') & (g.pair == 'ext3600to8000')),
         ('K9a (Base + V_ext100) − Base', lambda g: (g.base == 'base') & (g.variant == 'ext100'), lambda g: (g.base == 'base') & (g.variant == 'none') & (g.pair == 'ext100')),
         ('K9b (Base + V_ext1000) − Base', lambda g: (g.base == 'base') & (g.variant == 'ext1000'), lambda g: (g.base == 'base') & (g.variant == 'none') & (g.pair == 'ext1000')),
         ('K9c (Base + V_ext100) − (Base + V_ext)', lambda g: (g.base == 'base') & (g.variant == 'ext100'), lambda g: (g.base == 'base') & (g.variant == 'ext')),
         ('K9d (Base + V_ext1000) − (Base + V_ext)', lambda g: (g.base == 'base') & (g.variant == 'ext1000'), lambda g: (g.base == 'base') & (g.variant == 'ext'))]
    crow = []
    P('\n== 대비 (블록 = detector×seed 짝, 주 지표 places365 exVolc; 나머지는 방향 확인)')
    for name, sa, sb in K:
        c0 = con(sa, sb, 'p365ex')
        if c0 is None: P(f'{name}: 대기'); continue
        extra = []
        for pb in ('fasdd', 'dtest', 'sky', 'coco'):
            c = con(sa, sb, pb)
            if c: extra.append(f"{pb} {c['pct']:+.0f}% ({c['n_neg']}/{c['n']})"); crow.append(dict(contrast=name.strip(), probe=pb, **c))
        P(f"{name}: {c0['pct']:+.1f}% [{c0['lo']:+.1f}, {c0['hi']:+.1f}] {c0['verdict']} (블록 {c0['n']}, 감소 {c0['n_neg']}/{c0['n']}; {c0['by']}) || " + ' · '.join(extra)); crow.append(dict(contrast=name.strip(), probe='p365ex', **c0))
    pd.DataFrame(crow).to_csv(f'{out}/v2_contrasts_{A.tag}.csv', index=False)
    P('\n== run 별 (FAR %)')
    for r in D.sort_values(['det', 'base', 'seed', 'pair', 'variant']).itertuples():
        P(f"{r.run:34s} {r.pair}/{r.variant:4s} tau {r.tau:.3f} reach {r.reach} | p365ex {r.p365ex_far*100:.2f} fasdd {r.fasdd_far*100:.2f} dtest {r.dtest_far*100:.2f} | R_val F/S {r.R_val_fire:.3f}/{r.R_val_smoke:.3f}")
    open(f'{out}/v2_report_{A.tag}.txt', 'w').write('\n'.join(lines) + '\n')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['build', 'train', 'score', 'eval']); ap.add_argument('--run'); ap.add_argument('--variant', choices=['ext', 'in'])
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--tag', default=None, help='train/score: ckpt 이름(기본 = variant); eval: 산출 파일 날짜 태그')
    ap.add_argument('--neg_list', default=None, help='train(ext): 외부 음성을 이 리스트의 이미지에서 난 검출로 제한'); A = ap.parse_args()
    if A.cmd == 'eval' and not A.tag: A.tag = time.strftime('%y%m%d')
    dict(build=build, train=train, score=score, eval=evaluate)[A.cmd](A)
