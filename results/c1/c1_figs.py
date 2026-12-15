#!/usr/bin/env python
"""교수 C1 지시서 v3 §8 — Fig. C1-1(규모 곡선, A5000 G/S 와 3080 HN 을 별도 파일), C1-2(1,000장당 한계효과), C1-3(구성 대비 forest plot).
  입력: C1_02_run_level_metrics_a5k.csv(원래 FAR @ t_ref), C1_03_scale_paired_and_C1_04_marginal.csv, C1_05_composition_paired.csv, C1_1A_3080_boxFP_table.csv.
  규칙: x 로그축, 공통 seed 평균·90% t 구간, 미실험점(G 2000 은 있음; S 5000·7000·10000 없음) 표시 안 함, 3 seed 점은 속 빈 표식."""
import math, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
plt.rcParams.update({'font.family': 'Apple SD Gothic Neo', 'axes.unicode_minus': False, 'font.size': 10})
M = pd.read_csv('C1_02_run_level_metrics_a5k.csv'); P = M[M.eval_set == 'Places365 exVolc']
far = {(r.detector, r.train_arm, r.seed): r.far_pct for r in P.itertuples()}
DET = [('waam', 'WAAM'), ('v8n', 'YOLOv8n')]; COL = {'G': '#1f77b4', 'S': '#d62728'}
def tci(x):
    x = np.array(x, float); m = x.mean(); h = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else 0; return m, h
# ---------- Fig C1-1 (A5000)
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (det, lab) in zip(axes, DET):
    for k, L in (('G', [100, 250, 300, 500, 1000, 2000, 3600, 5000, 7000, 10000]), ('S', [250, 500, 1000, 2000, 3600])):
        xs, ms, hs, ns = [], [], [], []
        for n in L:
            a = f'nGc{n}' if k == 'G' else f'n3c{n}'
            red = [100 * (1 - far[(det, a, s)] / far[(det, 'base', s)]) for s in (3, 4, 5, 6, 7) if (det, a, s) in far]
            if len(red) < 2: continue
            m, h = tci(red); xs.append(n); ms.append(m); hs.append(h); ns.append(len(red))
        xs, ms, hs, ns = map(np.array, (xs, ms, hs, ns))
        ax.errorbar(xs, ms, yerr=hs, color=COL[k], marker='o', ms=4, lw=1.3, capsize=2, label=f'{k} ({"일반 COCO" if k == "G" else "혼동 장면 Commons"})')
        for x, m, n in zip(xs, ms, ns):
            if n < 5: ax.plot(x, m, 'o', ms=7, mfc='white', mec=COL[k], zorder=5)
    ax.set_xscale('log'); ax.set_xticks([100, 250, 500, 1000, 2000, 3600, 5000, 10000]); ax.set_xticklabels(['100', '250', '500', '1k', '2k', '3.6k', '5k', '10k'])
    ax.set_title(f'{lab} — A5000, 고정 Recall(t_ref), Places365 exVolc'); ax.set_xlabel('추가 음성 이미지 수(고유 장수, 로그축)'); ax.grid(alpha=.3)
axes[0].set_ylabel('Base 대비 이미지 오경보율 감소율 (%)'); axes[0].legend(loc='lower right', fontsize=9)
fig.text(0.5, -0.03, '점 = 공통 seed(3~7) 평균, 막대 = 90% t 구간(seed 블록). 속 빈 점 = 3 seed(G100·G300). 측정하지 않은 S 5,000 이상은 표시하지 않음. 3080 HN 사다리는 별도 그림(Fig. C1-1b).', ha='center', fontsize=8.5)
fig.tight_layout(); fig.savefig('fig/Fig_C1-1_a5k_scale_curve.png', dpi=200, bbox_inches='tight'); plt.close(fig)
# ---------- Fig C1-1b (3080 HN, 박스 FP)
T = pd.read_csv('C1_1A_3080_boxFP_table.csv')
fig, ax = plt.subplots(figsize=(5.2, 4))
for lab, c in (('WAAM', '#d62728'), ('YOLOv8n', '#555555')):
    d = T[(T.detector == lab) & (T.n_added > 0)]
    ax.errorbar(d.n_added, d.dFP_mean, yerr=d.dFP_sd, color=c, marker='s', ms=4, lw=1.3, capsize=2, label=f'{lab} (seed 0·1·2, 평균 ± SD)')
ax.axhline(0, color='k', lw=.6); ax.set_xscale('log'); ax.set_xticks([250, 500, 1000, 2000, 3600]); ax.set_xticklabels(['250', '500', '1k', '2k', '3.6k'])
ax.set_xlabel('HN(=S, 혼동 장면) 추가 장수(로그축)'); ax.set_ylabel('Places365 exVolc 박스 FP 변화 ΔFP (같은 seed Base 대비)')
ax.set_title('3080 세대 HN 사다리 — conf≥0.25 고정, 박스 FP'); ax.grid(alpha=.3); ax.legend(fontsize=8.5)
fig.text(0.5, -0.04, 'A5000 이미지 오경보율(Fig. C1-1)과 지표·운용점·seed·서버가 다르므로 같은 축에 겹치지 않음. 수치 = C1_1A_3080_boxFP_table.csv.', ha='center', fontsize=8)
fig.tight_layout(); fig.savefig('fig/Fig_C1-1b_3080_HN_boxFP.png', dpi=200, bbox_inches='tight'); plt.close(fig)
# ---------- Fig C1-2 (한계효과)
D = pd.read_csv('C1_03_scale_paired_and_C1_04_marginal.csv'); D = D[(D.kind == '인접') & (D.detector != '합침(참고)')]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (det, lab) in zip(axes, DET):
    for i, k in enumerate(('G', 'S')):
        d = D[(D.detector == lab) & (D.arm == k)].copy()
        d['xmid'] = [math.sqrt(max(int(a.replace('Base', '0')), 60) * int(b)) for a, b in (iv.split('→') for iv in d.interval)]
        ax.errorbar(d.xmid, d.M_pp_per_1000, yerr=[d.M_pp_per_1000 - d.M_ci_lo, d.M_ci_hi - d.M_pp_per_1000], color=COL[k], marker='o', ms=4, lw=1.2, capsize=2, label=f'{k}')
        for r in d.itertuples(): ax.annotate(r.interval.replace('Base', '0'), (r.xmid, r.M_pp_per_1000), textcoords='offset points', xytext=(0, 6 if k == 'G' else -12), fontsize=6.5, color=COL[k], ha='center')
    ax.set_xscale('log'); ax.set_yscale('symlog', linthresh=5); ax.axhline(0, color='k', lw=.6); ax.grid(alpha=.3, which='both')
    ax.set_yticks([-5, 0, 5, 10, 20, 50, 100, 150]); ax.set_yticklabels(['-5', '0', '5', '10', '20', '50', '100', '150'])
    ax.set_title(f'{lab} — 구간별 1,000장당 한계효과 M'); ax.set_xlabel('구간 중앙(기하평균, 로그축)')
axes[0].set_ylabel('M = ΔA / Δn × 1,000  (%p / 1,000장; symlog)'); axes[0].legend()
fig.text(0.5, -0.03, 'A(n) = 같은 seed Base 대비 FAR 감소율(%). 막대 = 90% t 구간(공통 seed 5). 3,600→5,000·7,000→10,000은 0을 포함(동등·미결) — 포화 입증이 아니라 "추가 개선 미검출". 수치 = C1_03_scale_paired_and_C1_04_marginal.csv.', ha='center', fontsize=8)
fig.tight_layout(); fig.savefig('fig/Fig_C1-2_marginal_effect.png', dpi=200, bbox_inches='tight'); plt.close(fig)
# ---------- Fig C1-3 (forest)
C = pd.read_csv('C1_05_composition_paired.csv')
ORDER = [('출처·장면 구성', ['O1000 − G1000', 'S1000 − G1000', 'S3600 − G3600', 'CF1000 − G1000', 'NH1000 − G1000']),
         ('선별(hardness·다양성)', ['HARD − RAND (G 풀, 점수)', 'CL-HARD − CL-RAND', 'CL-RAND − RAND', 'HARD − RAND (S 풀, 장면 유사도)', 'EASY − RAND (S 풀)']),
         ('고유 수 / 반복 노출', ['100×10 − G1000', '30×33 − 100×10', '10×100 − 100×10', 'O100×10 − O1000']),
         ('step 맞춘 복제 대조(DUP)', ['G1000 − DUP1000', 'G3600 − DUP3600', 'S3600 − DUP3600', 'DUP3600 − Base'])]
rows = [(g, c) for g, L in ORDER for c in L]
fig, axes = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
for ax, (det, lab) in zip(axes, DET):
    y = 0; ticks, labels = [], []
    for g, L in ORDER:
        y -= 1; ticks.append(y); labels.append(f'[{g}]'); 
        for c in L:
            y -= 1; r = C[(C.contrast == c) & (C.detector == lab)]
            ticks.append(y); labels.append(c.replace('−', '-'))
            if r.empty: continue
            r = r.iloc[0]; col = {'차이': '#1f77b4' if r.pct < 0 else '#d62728', '동등': '#2ca02c', '미결': '#7f7f7f'}[r.verdict]
            ax.plot([r.lo, r.hi], [y, y], color=col, lw=1.6); ax.plot(r.pct, y, 'o', color=col, ms=5)
            ax.text(min(r.hi, 110) + 2, y, f'{r.pct:+.1f}% [{r.lo:+.0f},{r.hi:+.0f}] {r.verdict} (n={r.n})', va='center', fontsize=7)
    ax.axvline(0, color='k', lw=.7); ax.axvspan(-13.04, 15, color='#2ca02c', alpha=.07)
    ax.set_xlim(-65, 175); ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8); ax.set_title(f'{lab} — Places365 exVolc, 같은 seed 대비(앞 - 뒤)'); ax.grid(axis='x', alpha=.3)
    ax.set_xlabel('상대 FAR 변화 (%) = 100 × (FAR_앞 / FAR_뒤 - 1); 음수 = 앞쪽이 낮음')
for t in axes[0].get_yticklabels():
    if t.get_text().startswith('['): t.set_fontweight('bold')
fig.text(0.5, -0.02, '점 = 로그비 평균의 역변환, 선 = 90% t 구간(블록 = seed, n = 공통 seed 수). 연두 띠 = ±15% 밴드(문서 43 §D-4; 지시서 ±δ). 파랑 = 차이(감소), 빨강 = 차이(증가), 초록 = 동등, 회색 = 미결. 판정은 참고 재계산이며 정본은 각 번호 문서.', ha='center', fontsize=8)
fig.tight_layout(); fig.savefig('fig/Fig_C1-3_composition_forest.png', dpi=200, bbox_inches='tight'); plt.close(fig)
print('figs ok')
