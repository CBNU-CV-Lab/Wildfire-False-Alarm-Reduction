#!/usr/bin/env python
"""C2 잔여 FP 분석 (교수 체크리스트 C2-01·02·07·08·09; 탐색적·기술 통계, 판정 없음).
c3_compare 의 DEF 목록(c ≥ 0.25)·재매칭·운용점(C3_04_final_config)을 그대로 재사용한다. 학습·추론 없음, CPU.

오류 유형(DEF 매칭 기준, D-Fire Test·FASDD-UAV; 지시서 6.2.3 4유형에 대응, 정의는 이 스크립트가 고정):
  class_confusion = 다른 클래스 GT 와 IoU ≥ 0.5 이고 같은 클래스 GT 와는 < 0.5
  duplicate       = 같은 클래스 GT 와 IoU ≥ 0.5 이지만 그 GT 는 이미 다른(더 높은 c) 검출에 매칭됨
  localization    = 어떤 GT 와도 IoU < 0.5 이지만 > 0
  background      = 모든 GT 와 IoU = 0 (무라벨 이미지 포함)
Places365: 장면 카테고리(places365_val.txt) · 장면군(p365_scene_map_260831.json) 별 DEF FP · 조건별 잔여 FP · 경보 이미지.
대표 이미지: HN3600 seed 3(WAAM·v8n) — Places365 V-ext 잔여 FP(장면군별 상위 c 2장) · V-ext 가 제거한 FP(D 는 유지, 상위 c 4장) · Test/FASDD 유형별 잔여 FP 상위 c 2장.
사용: python scripts/verify_v2/c2_residual.py --tag 261016
"""
import argparse, json, math, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c3_compare import *
from PIL import Image, ImageDraw

CONDS2 = ('DEF', 'D', 'Vin', 'Vext', 'CVext')


def matched_gt(sd, k, keep):
    s, e, gcls, M = sd.imgs[k]; used = np.zeros(len(gcls), dtype=bool); mg = np.full(e - s, -1)
    for i in range(e - s):
        if not keep[s + i]: continue
        cand = (gcls == sd.cls[s + i]) & ~used
        if cand.any():
            j = np.flatnonzero(cand)[np.argmax(M[i, cand])]
            if M[i, j] >= IOU: used[j] = True; mg[i] = j
    return mg


def fp_types(sd, keep):
    """DEF(keep=all) 매칭 기준 검출별 유형. 반환 object 배열: tp / class_confusion / duplicate / localization / background"""
    typ = np.full(sd.n, 'background', dtype=object)
    for k, (s, e, gcls, M) in enumerate(sd.imgs):
        if gcls is None: continue
        mg = matched_gt(sd, k, keep)
        for i in range(e - s):
            if mg[i] >= 0: typ[s + i] = 'tp'; continue
            same = gcls == sd.cls[s + i]; any_max = float(M[i].max()); same_max = float(M[i, same].max()) if same.any() else 0.0
            typ[s + i] = 'duplicate' if same_max >= IOU else 'class_confusion' if any_max >= IOU else 'localization' if any_max > 0 else 'background'
    return typ


def draw(img_path, boxes, out, title):
    """boxes: list of (xyxy, color, label)"""
    im = Image.open(img_path).convert('RGB'); W, H = im.size; sc = max(1.0, 512 / max(W, H)); im = im.resize((int(W * sc), int(H * sc))); d = ImageDraw.Draw(im)
    for (x1, y1, x2, y2), col, lab in boxes:
        d.rectangle([x1 * sc, y1 * sc, x2 * sc, y2 * sc], outline=col, width=3); d.text((x1 * sc + 2, max(0, y1 * sc - 12)), lab, fill=col)
    d.text((2, 2), title, fill='yellow'); im.save(out, quality=90)


def main(A):
    cfg = json.load(open(f'{OUT}/C3_04_final_config_{A.tag}.json'))['per_run_cond']; meta = load_meta(); outd = f'{OUT}/c2'; os.makedirs(f'{outd}/examples', exist_ok=True)
    runs_all = [(d, st, sd) for st in STATES for d in DETS for sd in SEEDS]; exc = excluded_test(run_name(*runs_all[0])); G = gt_all(exc)
    rows, prow, ex = [], [], []
    for det, state, seed in runs_all:
        run_ = run_name(det, state, seed); t0 = time.time(); S = load_run(run_, G, meta)
        for key in ('dtest', 'fasdd', 'p365'):
            sd = S[key]; allk = np.ones(sd.n, dtype=bool); typ = fp_types(sd, allk) if key != 'p365' else np.full(sd.n, 'background', dtype=object)
            cat = np.array([meta['cat_of'].get(f, '') for f in sd.files]) if key == 'p365' else None
            grp = np.array([meta['grp_of_cat'].get(c, 'other') for c in cat]) if key == 'p365' else None
            keeps = {}
            for cond in CONDS2:
                c = cfg[f'{run_}|{cond}']; t = c['t']; u = c['u_d']; T = c['T']
                if t is None: continue
                g = gscore(sd, cond, T, u); keeps[cond] = g >= (float('inf') if t == 'Infinity' else t)
            for cond, keep in keeps.items():
                isfp = typ != 'tp'
                if key != 'p365':
                    for ty in ('background', 'localization', 'class_confusion', 'duplicate'):
                        for cl in (0, 1):
                            for lo, hi in ((C0, 0.5), (0.5, 0.8), (0.8, 1.01)):
                                m = (typ == ty) & (sd.cls == cl) & (sd.c >= lo) & (sd.c < hi)
                                if m.any(): rows.append(dict(run=run_, det=det, state=state, seed=seed, set=key, cond=cond, fp_type=ty, cls=CLSN[cl], c_bin=f'[{lo:.2f},{min(hi, 1):.2f})', n_DEF_FP=int(m.sum()), n_residual=int((m & keep).sum()), n_removed=int((m & ~keep).sum())))
                    # 무화재 이미지 vs 화재 이미지의 FP (C2-02)
                    for nm, m in (('fire_free_image', sd.neg), ('fire_image', ~sd.neg)):
                        mm = isfp & m; rows.append(dict(run=run_, det=det, state=state, seed=seed, set=key, cond=cond, fp_type=f'ALL@{nm}', cls='all', c_bin='all', n_DEF_FP=int(mm.sum()), n_residual=int((mm & keep).sum()), n_removed=int((mm & ~keep).sum()),
                                                      alarm_images_DEF=int(len(set(sd.files[mm]))) if nm == 'fire_free_image' else None, alarm_images=int(len(set(sd.files[mm & keep]))) if nm == 'fire_free_image' else None))
                else:
                    for cname in sorted(set(cat)):
                        m = cat == cname
                        prow.append(dict(run=run_, det=det, state=state, seed=seed, cond=cond, category=cname, group=meta['grp_of_cat'].get(cname, 'other'), n_DEF_FP=int(m.sum()), n_residual=int((m & keep).sum()),
                                         alarm_DEF=int(len(set(sd.files[m]))), alarm=int(len(set(sd.files[m & keep]))), n_images_cat=sum(1 for f, c in meta['cat_of'].items() if c == cname and f not in meta['volc'])))
            # 대표 이미지 (HN3600 seed 3)
            if state == 'hn3600' and seed == USEED and 'Vext' in keeps and 'D' in keeps:
                kv, kd = keeps['Vext'], keeps['D']; v = sd.v_ext
                if key == 'p365':
                    for gname in meta['scene_groups'] + ['other']:
                        idx = np.flatnonzero(kv & (grp == gname)); idx = idx[np.argsort(-sd.c[idx])][:2]
                        for n, i in enumerate(idx):
                            fn = f'{outd}/examples/{det}_hn3600_s3_p365_residual_Vext_{gname}_{n}.jpg'; p = f'data/places365/val_256/{sd.files[i]}'
                            draw(p, [(sd.box[i], 'red', f'{CLSN[sd.cls[i]]} c={sd.c[i]:.2f} v={v[i]:.2f}')], fn, f'잔여 FP(V-ext 유지) {cat[i]}'); ex.append(dict(file=fn, run=run_, set=key, kind='residual_after_Vext', image=sd.files[i], category=cat[i], group=gname, cls=CLSN[sd.cls[i]], c=sd.c[i], v=v[i], kept_D=bool(kd[i])))
                    idx = np.flatnonzero(~kv & kd); idx = idx[np.argsort(-sd.c[idx])][:4]
                    for n, i in enumerate(idx):
                        fn = f'{outd}/examples/{det}_hn3600_s3_p365_removed_by_Vext_{n}.jpg'; p = f'data/places365/val_256/{sd.files[i]}'
                        draw(p, [(sd.box[i], 'orange', f'{CLSN[sd.cls[i]]} c={sd.c[i]:.2f} v={v[i]:.2f}')], fn, f'V-ext 제거(D 유지) {cat[i]}'); ex.append(dict(file=fn, run=run_, set=key, kind='removed_by_Vext_kept_by_D', image=sd.files[i], category=cat[i], group=grp[i], cls=CLSN[sd.cls[i]], c=sd.c[i], v=v[i], kept_D=True))
                else:
                    for ty in ('background', 'localization', 'class_confusion', 'duplicate'):
                        idx = np.flatnonzero(kv & (typ == ty)); idx = idx[np.argsort(-sd.c[idx])][:2]
                        for n, i in enumerate(idx):
                            fn = f'{outd}/examples/{det}_hn3600_s3_{key}_residual_Vext_{ty}_{n}.jpg'; p = sd.df.image_path.iloc[i]
                            gts = [(b, 'lime', f'GT {CLSN[c]}') for c, b in G[key].get(sd.files[i], [])]
                            draw(p, gts + [(sd.box[i], 'red', f'{CLSN[sd.cls[i]]} c={sd.c[i]:.2f} v={v[i]:.2f}')], fn, f'잔여 FP(V-ext 유지) {ty}'); ex.append(dict(file=fn, run=run_, set=key, kind=f'residual_after_Vext_{ty}', image=sd.files[i], category='', group='', cls=CLSN[sd.cls[i]], c=sd.c[i], v=v[i], kept_D=bool(kd[i])))
        print(f'{run_} {time.time() - t0:.0f}s', flush=True)
    R = pd.DataFrame(rows); Pp = pd.DataFrame(prow); E = pd.DataFrame(ex)
    R.to_csv(f'{outd}/c2_fp_types_{A.tag}.csv', index=False); Pp.to_csv(f'{outd}/c2_p365_categories_{A.tag}.csv', index=False); E.to_csv(f'{outd}/c2_examples_{A.tag}.csv', index=False)
    # 요약 보고
    L = []
    def P(*a): s = ' '.join(str(x) for x in a); print(s); L.append(s)
    P(f'# c2_residual tag={A.tag} {time.strftime("%F %T")} | DEF c ≥ {C0} | 운용점 = C3_04_final_config_{A.tag}.json')
    P('\n== 유형별 DEF FP 구성과 조건별 잔여율 (state·detector 합산 3 seed; Test / FASDD)')
    sub = R[~R.fp_type.str.startswith('ALL')]
    for key in ('dtest', 'fasdd'):
        for state in STATES:
            for det in DETS:
                g = sub[(sub.set == key) & (sub.state == state) & (sub.det == det)]
                base = g[g.cond == 'DEF'].groupby('fp_type').n_DEF_FP.sum(); tot = base.sum()
                P(f'-- {LBL[key]} {state} {det}: DEF FP {tot} = ' + ', '.join(f'{ty} {base.get(ty, 0)} ({base.get(ty, 0) / max(1, tot) * 100:.0f}%)' for ty in ('background', 'localization', 'class_confusion', 'duplicate')))
                for cond in ('D', 'Vin', 'Vext', 'CVext'):
                    gg = g[g.cond == cond].groupby('fp_type').n_residual.sum()
                    P(f'   {CNAME[cond]:8s} 잔여 ' + ', '.join(f'{ty} {gg.get(ty, 0)}/{base.get(ty, 0)} ({gg.get(ty, 0) / max(1, base.get(ty, 0)) * 100:.0f}%)' for ty in ('background', 'localization', 'class_confusion', 'duplicate')))
    P('\n== 무화재 이미지 FP vs 화재 이미지 FP (C2-02; state·detector 합산 3 seed)')
    for key in ('dtest', 'fasdd'):
        for state in STATES:
            for det in DETS:
                g = R[(R.set == key) & (R.state == state) & (R.det == det) & R.fp_type.str.startswith('ALL')]
                for cond in CONDS2:
                    gg = g[g.cond == cond]; a = gg[gg.fp_type == 'ALL@fire_free_image']; b = gg[gg.fp_type == 'ALL@fire_image']
                    if len(a) and len(b): P(f'{LBL[key]} {state} {det} {CNAME[cond]:8s}: 무화재 이미지 FP {int(a.n_residual.sum())} (경보 이미지 {int(a.alarm_images.sum())}) | 화재 이미지 FP {int(b.n_residual.sum())}')
    P('\n== Places365 장면군별 (state·detector 합산 3 seed; DEF FP → 잔여 FP, 경보 이미지 DEF → 조건)')
    for state in STATES:
        for det in DETS:
            g = Pp[(Pp.state == state) & (Pp.det == det)]
            for cond in CONDS2:
                gg = g[g.cond == cond].groupby('group').agg(n_DEF_FP=('n_DEF_FP', 'sum'), n_residual=('n_residual', 'sum'), alarm_DEF=('alarm_DEF', 'sum'), alarm=('alarm', 'sum'))
                P(f'{state} {det} {CNAME[cond]:8s}: ' + ' | '.join(f'{gname} FP {r.n_DEF_FP}→{r.n_residual}, 경보 {r.alarm_DEF}→{r.alarm}' for gname, r in gg.iterrows()))
    P('\n== Places365 카테고리 상위 20 (HN3600, 두 detector 3 seed 합산; DEF FP → D → V-ext 잔여, 카테고리 이미지 수)')
    g = Pp[Pp.state == 'hn3600']; top = g[g.cond == 'DEF'].groupby('category').n_DEF_FP.sum().sort_values(ascending=False).head(20)
    for cname, n in top.items():
        gd = g[(g.cond == 'D') & (g.category == cname)].n_residual.sum(); gv = g[(g.cond == 'Vext') & (g.category == cname)].n_residual.sum(); ni = g[(g.cond == 'DEF') & (g.category == cname)].n_images_cat.iloc[0]
        P(f'{cname:28s} {meta["grp_of_cat"].get(cname, "other"):12s} DEF {n:5d} → D {gd:5d} → V-ext {gv:5d} | 이미지 {ni}')
    P(f'\n대표 이미지 {len(E)}장 → {outd}/examples/ (목록 c2_examples_{A.tag}.csv)')
    open(f'{outd}/c2_report_{A.tag}.txt', 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='261016'); main(ap.parse_args())
