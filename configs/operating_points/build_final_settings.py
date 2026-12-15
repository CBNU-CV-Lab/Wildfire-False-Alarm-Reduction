#!/usr/bin/env python3
"""12.2 최종 설정 파일 분해 (2026-10-30, 준비만·잠금 아님). 입력(로컬 사본): ../c3s67_261018/runs/analysis_62/C3_04_final_config_261018s67.json(94d553f5) + C3_01_model_registry_261018s67.csv + C3_03_val_settings_261018s67.csv.
출력: operating_points/final_settings_{detector}_seed{s}_a5k_{condition}.json (세대 A5000, 조건 Base·HN3600·G3600) — 지시서 12.2 필드명(final_verifier_upper_bound, final_operating_threshold, calibration_T)과 ckpt 경로·md5·후처리 조건별 값, 선택 규칙·Val 기준값. 후보 평가 필드(u_cmp·τ_cmp)는 포함하지 않음(7장 임시값 분리).
색인: operating_points/index_261030.csv. 사용: python3 -I build_final_settings.py"""
import json, csv, os, hashlib
os.chdir(os.path.dirname(os.path.abspath(__file__))); A = '../c3s67_261018/runs/analysis_62'
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()[:8]
cfg = json.load(open(f'{A}/C3_04_final_config_261018s67.json')); prc = cfg['per_run_cond']
reg = {r['run']: r for r in csv.DictReader(open(f'{A}/C3_01_model_registry_261018s67.csv'))}
val = {}
for r in csv.DictReader(open(f'{A}/C3_03_val_settings_261018s67.csv')): val[(r['run'], r['cond'])] = r
DET = {'waam': 'WAAM', 'v8n': 'YOLOv8n'}; STATE = {'base': 'Base', 'hn3600': 'HN3600', 'g3600': 'G3600'}; CN = {'DEF': 'Detector-Default', 'D': 'D', 'C': 'C', 'Vin': 'V-in', 'CVin': 'C+V-in', 'Vext': 'V-ext', 'CVext': 'C+V-ext'}
idx = []
for run, R in reg.items():
    det, state, seed = R['det'], R['state'], int(R['seed']); conds = {}
    for c in ('DEF', 'D', 'C', 'Vin', 'CVin', 'Vext', 'CVext'):
        k = f'{run}|{c}'
        if k not in prc: continue
        p = prc[k]; v = val.get((run, c), {})
        conds[CN[c]] = dict(final_verifier_upper_bound=p['u_d'], final_operating_threshold=(None if p['t'] in (None, '-Infinity', float('-inf')) else p['t']), calibration_T=p['T'],
                            verifier_ckpt=(R['V_in_ckpt'] if 'in' in c else (R['V_ext3600to8000_ckpt'] or R['V_ext_ckpt']) if 'ext' in c else None), verifier_md5=(R['V_in_md5'] if 'in' in c else (R['V_ext3600to8000_md5'] or R['V_ext_md5']) if 'ext' in c else None),
                            score_rule=('c' if c == 'D' else 'calibrate(c,T)' if c == 'C' else ('calibrate(c,T)*v' if c.startswith('CV') else 'c*v') if c != 'DEF' else 'c>=0.25'),
                            val_reach=v.get('reach'), val_TP_fire=v.get('val_TP_fire'), val_TP_smoke=v.get('val_TP_smoke'), val_FP=v.get('val_FP'), val_R0_fire=v.get('val_R0_fire'), val_R0_smoke=v.get('val_R0_smoke'), needF=v.get('needF'), needS=v.get('needS'))
    out = dict(generation='A5000', detector=DET[det], seed=seed, training_condition=STATE[state], run_id=run, detector_ckpt=R['detector_ckpt'], detector_md5=R['detector_md5'], detection_cache=R['cache_dir'] + 'places365_c10/ etc. (conf 0.10 cache, DEF = c >= 0.25)',
               selection_set=cfg['selection_set'], recall_budget_pp=cfg['budget_pp'], u_candidates=cfg['u_candidates'], u_selection_seed=cfg['u_seed'], rule_t=cfg['rule_t'], rule_u=cfg['rule_u'], T_method=cfg['T_method'], iou=cfg['iou'], frozen_at=cfg['frozen_at'], source_config='C3_04_final_config_261018s67.json', source_config_md5=md5(f'{A}/C3_04_final_config_261018s67.json'), conditions=conds)
    fn = f'operating_points/final_settings_{DET[det]}_seed{seed}_a5k_{STATE[state]}.json'; json.dump(out, open(fn, 'w'), indent=1, ensure_ascii=False)
    idx.append(dict(file=fn, md5=md5(fn), generation='A5000', detector=DET[det], seed=seed, training_condition=STATE[state], run_id=run, n_conditions=len(conds), conditions=';'.join(conds)))
with open('operating_points/index_261030.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(idx[0])); w.writeheader(); w.writerows(idx)
print(len(idx), 'files; e.g.', idx[0])
