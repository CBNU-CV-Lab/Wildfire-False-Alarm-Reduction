#!/usr/bin/env python
"""Fire R1 E5 보완(교수 v3.5 E5 제출 형식). r1_e5_aggregate.py 산출물에 덧붙인다. 정의는 바꾸지 않는다.
1) E5_frame.csv에 timestamp(파일명 앞 숫자 = Unix 시각, KST/UTC 변환 없이 정수)·발화 기준 초(파일명 뒤 숫자) 열 추가 → E5_frame_ts.csv
2) 학습 반복(seed) 변동: 문서 90 hpwren_compare.py의 contrast()와 같은 방법(블록 = det × seed, 로그비 평균, 90% t CI, 0 경보 블록은 제외)으로
   C1 G3600 − DUP3600, C3 V-ext − D(Base, HN3600)를 낸다. 이 CI는 문서 93 §5에 등록하지 않은 참고값이다(판정 아님).
3) 경보가 한 번이라도 있었던 카메라만의 개선·동일·악화 수(두 조건 모두 0인 카메라 수 따로).
사용: python scripts/r1_e5_supplement.py --dir runs/analysis_r1/e5"""
import argparse, math, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('--dir', default='runs/analysis_r1/e5'); A = ap.parse_args()
F = pd.read_csv(f'{A.dir}/E5_frame.csv')
st = F.image_file.str.replace('.jpg', '', regex=False).str.split('_', n=1)
F['timestamp_unix'] = st.str[0].astype('int64'); F['sec_from_ignition'] = st.str[1].astype(int)
F.to_csv(f'{A.dir}/E5_frame_ts.csv', index=False)
R = pd.read_csv(f'{A.dir}/E5_runs.csv'); C = pd.read_csv(f'{A.dir}/E5_camera.csv')
TT = {4: 2.132, 9: 1.833, 5: 2.015, 8: 1.860, 7: 1.895, 6: 1.943, 3: 2.353}
def contrast(xa, xb):  # 문서 90 contrast(): log(B/A), 둘 다 > 0인 블록만
    v = [math.log(b / a) for a, b in zip(xa, xb) if a > 0 and b > 0]
    if len(v) < 3: return dict(n=len(v))
    m = float(np.mean(v)); h = TT[len(v) - 1] * float(np.std(v, ddof=1)) / math.sqrt(len(v)); p = lambda z: 100 * (math.exp(z) - 1)
    return dict(n=len(v), pct=p(m), lo=p(m - h), hi=p(m + h), n_neg=sum(x < 0 for x in v), n_pos=sum(x > 0 for x in v))
out = []; cam = []
SPEC = [('C1', 't_ref', None, 'DUP3600', 'G3600'), ('C1', 'conf025', None, 'DUP3600', 'G3600'), ('C3', None, 'Base', 'D', 'V-ext'), ('C3', None, 'HN3600', 'D', 'V-ext')]
for comp, op, state, a, b in SPEC:
    for dets in (('waam', 'v8n'), ('waam',), ('v8n',)):
        if comp == 'C1': X = R[(R.comparison == 'C1') & (R.method == op) & R.detector.isin(dets)]; ka, kb = X[X.condition == a], X[X.condition == b]
        else: X = R[(R.comparison == 'C3') & (R.condition == state) & R.detector.isin(dets)]; ka, kb = X[X.method == a], X[X.method == b]
        m = ka.merge(kb, on=['detector', 'seed'], suffixes=('_A', '_B'))
        for metric in ('far_cam', 'far_img'):
            out.append(dict(comparison=comp, op=op or 'C3', state=state or '-', A=a, B=b, detectors='+'.join(dets), metric=metric,
                            n_blocks=len(m), n_zero_blocks=int(((m[f'{metric}_A'] == 0) | (m[f'{metric}_B'] == 0)).sum()), **contrast(m[f'{metric}_A'], m[f'{metric}_B'])))
        if comp == 'C1': Y = C[(C.comparison == 'C1') & (C.method == op) & C.detector.isin(dets)]; ca, cb = Y[Y.condition == a], Y[Y.condition == b]
        else: Y = C[(C.comparison == 'C3') & (C.condition == state) & C.detector.isin(dets)]; ca, cb = Y[Y.method == a], Y[Y.method == b]
        mm = ca[['detector', 'seed', 'camera', 'rate', 'n_alarms']].merge(cb[['detector', 'seed', 'camera', 'rate', 'n_alarms']], on=['detector', 'seed', 'camera'], suffixes=('_A', '_B'))
        g = mm.groupby('camera'); dc = (g.rate_B.mean() - g.rate_A.mean()) * 100; anyal = (g.n_alarms_A.sum() + g.n_alarms_B.sum()) > 0
        d1 = dc[anyal]
        cam.append(dict(comparison=comp, op=op or 'C3', state=state or '-', detectors='+'.join(dets), n_cam=len(dc), cams_zero_both=int((~anyal).sum()),
                        cams_with_alarm=int(anyal.sum()), improved=int((d1 < 0).sum()), same=int((d1 == 0).sum()), worse=int((d1 > 0).sum()),
                        median_pp_alarmcams=float(d1.median()), q1_pp_alarmcams=float(d1.quantile(.25)), q3_pp_alarmcams=float(d1.quantile(.75))))
O = pd.DataFrame(out); O.to_csv(f'{A.dir}/E5_seed_ci.csv', index=False)
K = pd.DataFrame(cam); K.to_csv(f'{A.dir}/E5_camera_alarmcams.csv', index=False)
pd.set_option('display.width', 220)
print(O[O.metric == 'far_cam'].round(1).to_string(index=False)); print(K.round(2).to_string(index=False))
