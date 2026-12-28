"""Tables S1 and S2: verifier backbone, crop expansion, and input-representation selection.
Input: per_verifier/*.json (one fuse_eval.py result per verifier; seed 0, 1, 2 = configuration-selection runs 1, 2, 3).
Output: selection_runs.csv, table_S1.csv, table_S2.csv. Run from the repository root."""
import glob, json, os
import pandas as pd
D = os.path.dirname(os.path.abspath(__file__)); rows = []
for f in sorted(glob.glob(f'{D}/per_verifier/*.json')):
    r = json.load(open(f)); a, b = r['base'], r['after']
    rows.append(dict(detector=r['detector'], selection_run=r['seed'] + 1, backbone=r['backbone'], crop=r['ratio'], input=r['cond'], n_params=r['n_params'], fp_before=a['fp'], fp_after=b['fp'],
                     fp_reduction_pct=100 * (a['fp'] - b['fp']) / a['fp'], recall_loss_fire_pp=r['dR_fire_pp'], recall_loss_smoke_pp=r['dR_smoke_pp'], threshold=r['tau_cmp'], source=os.path.basename(f)))
R = pd.DataFrame(rows).sort_values(['selection_run', 'backbone', 'crop', 'input', 'detector']); R.to_csv(f'{D}/selection_runs.csv', index=False)
f = R[(R.selection_run == 1) & (R.input == 'full')]; T = f.pivot_table(index=['backbone', 'crop', 'n_params'], columns='detector', values='fp_reduction_pct').reset_index(); T['mean'] = T[['YOLOv8n', 'WAE-YOLO']].mean(axis=1)
S1 = pd.concat([T[T.crop == 2.0].sort_values('mean', ascending=False).assign(stage='backbone'), T[T.backbone == 'mnv3s'].assign(stage='crop')]); S1.round(2).to_csv(f'{D}/table_S1.csv', index=False)
g = R[R.selection_run.isin([1, 2]) & (R.backbone == 'mnv3s') & (R.crop == 2.0) & R.input.isin(['full', 'masked'])]
S2 = g.groupby('input').fp_reduction_pct.agg(['count', 'mean']).reset_index(); S2.round(2).to_csv(f'{D}/table_S2.csv', index=False)
print(S1.round(2).to_string(index=False)); print(S2.round(2).to_string(index=False))
