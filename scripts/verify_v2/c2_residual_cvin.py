#!/usr/bin/env python
"""c2_residual.py(10/16, tag 261016) 의 보완판 (2026-10-30): 조건 목록에 C+V-in(CVin) 을 추가해 같은 모델·seed(3·4·5)·평가 자료·검출 ID(c10 캐시 ≥0.25)·유형 정의·운용점(C3_04_final_config_261016.json)으로 다시 집계.
대표 이미지 생성은 하지 않는다. 기존 조건(DEF·D·Vin·Vext·CVext) 행은 c2_fp_types_261016.csv 와 전수 일치해야 한다(회귀 검사). 출력: runs/analysis_62/c2_cvin_261030/."""
import os, sys, json, time, argparse
import numpy as np, pandas as pd
sys.path.insert(0, 'scripts/verify_v2')
from c3_compare import *
from c2_residual import fp_types
CONDS3 = ('DEF', 'D', 'Vin', 'CVin', 'Vext', 'CVext')
def main(tag):
    cfg = json.load(open(f'{OUT}/C3_04_final_config_{tag}.json'))['per_run_cond']; meta = load_meta(); outd = f'{OUT}/c2_cvin_261030'; os.makedirs(outd, exist_ok=True)
    runs_all = [(d, st, sd) for st in STATES for d in DETS for sd in SEEDS]; exc = excluded_test(run_name(*runs_all[0])); G = gt_all(exc)
    rows, prow = [], []
    for det, state, seed in runs_all:
        run_ = run_name(det, state, seed); t0 = time.time(); S = load_run(run_, G, meta)
        for key in ('dtest', 'fasdd', 'p365'):
            sd = S[key]; allk = np.ones(sd.n, dtype=bool); typ = fp_types(sd, allk) if key != 'p365' else np.full(sd.n, 'background', dtype=object)
            cat = np.array([meta['cat_of'].get(f, '') for f in sd.files]) if key == 'p365' else None
            keeps = {}
            for cond in CONDS3:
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
                    for nm, m in (('fire_free_image', sd.neg), ('fire_image', ~sd.neg)):
                        mm = isfp & m; rows.append(dict(run=run_, det=det, state=state, seed=seed, set=key, cond=cond, fp_type=f'ALL@{nm}', cls='all', c_bin='all', n_DEF_FP=int(mm.sum()), n_residual=int((mm & keep).sum()), n_removed=int((mm & ~keep).sum()),
                                                      alarm_images_DEF=int(len(set(sd.files[mm]))) if nm == 'fire_free_image' else None, alarm_images=int(len(set(sd.files[mm & keep]))) if nm == 'fire_free_image' else None))
                        # 추가: 화재 이미지 / 무화재 이미지별 유형 분해 (C+V-in 세부 분해 요청)
                        if nm in ('fire_free_image', 'fire_image'):
                            for ty in ('background', 'localization', 'class_confusion', 'duplicate'):
                                for cl in (0, 1):
                                    m2 = (typ == ty) & (sd.cls == cl) & m
                                    if m2.any(): rows.append(dict(run=run_, det=det, state=state, seed=seed, set=key, cond=cond, fp_type=f'{ty}@{nm}', cls=CLSN[cl], c_bin='all', n_DEF_FP=int(m2.sum()), n_residual=int((m2 & keep).sum()), n_removed=int((m2 & ~keep).sum())))
                else:
                    for cname in sorted(set(cat)):
                        m = cat == cname
                        prow.append(dict(run=run_, det=det, state=state, seed=seed, cond=cond, category=cname, group=meta['grp_of_cat'].get(cname, 'other'), n_DEF_FP=int(m.sum()), n_residual=int((m & keep).sum()),
                                         alarm_DEF=int(len(set(sd.files[m]))), alarm=int(len(set(sd.files[m & keep]))), n_images_cat=sum(1 for f, c in meta['cat_of'].items() if c == cname and f not in meta['volc'])))
        print(f'{run_} {time.time() - t0:.0f}s', flush=True)
    Rr = pd.DataFrame(rows); Pp = pd.DataFrame(prow)
    Rr.to_csv(f'{outd}/c2_fp_types_cvin_{tag}.csv', index=False); Pp.to_csv(f'{outd}/c2_p365_categories_cvin_{tag}.csv', index=False)
    # 회귀: 기존 조건 행 == 10/16 파일
    old = pd.read_csv(f'{OUT}/c2/c2_fp_types_{tag}.csv'); K = ['run', 'set', 'cond', 'fp_type', 'cls', 'c_bin']
    new = Rr[Rr.cond.isin(old.cond.unique()) & Rr.fp_type.isin(old.fp_type.unique())]
    m = old.merge(new, on=K, suffixes=('_old', '_new'), how='outer', indicator=True)
    bad = m[(m._merge != 'both') | (m.n_DEF_FP_old != m.n_DEF_FP_new) | (m.n_residual_old != m.n_residual_new) | (m.n_removed_old != m.n_removed_new)]
    chk = dict(old_rows=len(old), new_rows_same_conds=len(new), mismatched=len(bad), identity_ok=bool((Rr.n_DEF_FP == Rr.n_residual + Rr.n_removed).all()))
    oldp = pd.read_csv(f'{OUT}/c2/c2_p365_categories_{tag}.csv'); mp = oldp.merge(Pp[Pp.cond.isin(oldp.cond.unique())], on=['run', 'cond', 'category'], suffixes=('_old', '_new'), how='outer', indicator=True)
    chk['p365_mismatched'] = int(((mp._merge != 'both') | (mp.n_residual_old != mp.n_residual_new) | (mp.alarm_old != mp.alarm_new)).sum()); chk['p365_old_rows'] = len(oldp)
    json.dump(chk, open(f'{outd}/regression_check.json', 'w'), indent=1); print('regression', chk)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='261016'); main(ap.parse_args().tag)
