#!/usr/bin/env python
"""11장 규약 latency 재측정 r6 — r5 와 같은 설계에 V-in / C+V-in 파이프라인 추가(같은 세션에서 DEF·V-ext 도 다시 측정해 비교 가능하게 함). 2026-10-30.
파이프라인 5개: DEF / V-in / C+V-in / V-ext / C+V-ext. 반복 K=6, 순서 = 기본 순서의 5개 순환 + 역순(각 파이프라인이 각 위치에 1회 이상). 설정 latency_cfg_r6_261018s67.json (C3_04 per_run_cond V-in·C+V-in·V-ext·C+V-ext + C3_01 ckpt md5).
(r5 원문 docstring 이하)
 — r4와 같은 설정(latency_cfg_r4_261018s67.json, eff300_seed42, GPU 0, FP32, batch 1, cudnn.benchmark off, conf 0.25, NMS 0.7, imgsz 640)에
순서 영향·첫 패스 비용·GPU 상태를 통제하기 위한 설계만 추가. 2026-10-29.
설계(사전 등록, 실행 전 고정):
  1) 준비 실행: 300장 전부를 DEF / V-ext / C+V-ext 세 파이프라인으로 한 번씩 통과(미계측) → 모든 verifier batch shape·메모리 할당을 계측 전에 끝냄.
  2) 계측: K=6 반복. 반복 k마다 세 파이프라인의 실행 순서를 3! = 6 순열 중 k번째로 고정하고, 이미지 i마다 세 파이프라인을 그 순서로 연달아 실행(이미지 단위 교차).
     각 파이프라인은 매번 detector부터 다시 실행하므로 t_total = t_det + t_crop + t_ver + t_fuse 가 그 파이프라인의 온전한 처리 시간.
  3) 동기화: 각 단계 전후 cuda.synchronize, perf_counter.
  4) GPU 상태 기록: 반복 시작·끝 및 50장마다 nvidia-smi clocks.sm/clocks.mem/pstate/power/temp/util (계측 구간 밖에서 호출).
  5) 전체 반복·전체 이미지 행을 보존(선별 없음). 요약은 사후 분석 스크립트에서.
사용: CUDA_VISIBLE_DEVICES=0 python scripts/verify7/latency_ch11_r6.py --config runs/verify7/final/ch11/latency_cfg_r4_261018s67.json --tag ch11_r5 --out_dir final_results/efficiency"""
import argparse, hashlib, itertools, json, os, platform, subprocess, sys, time
import numpy as np, pandas as pd, cv2, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import build_model, count_params, crop_geom, make_crop, to_input
from final_common import calibrate
import ultralytics
from ultralytics import YOLO
ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True); ap.add_argument('--list', default='data/lists/eff300_seed42.txt')
ap.add_argument('--reps', type=int, default=6); ap.add_argument('--device', default='cuda:0'); ap.add_argument('--tag', default='ch11_r5'); ap.add_argument('--out_dir', default='final_results/efficiency')
A = ap.parse_args()
torch.backends.cudnn.benchmark = False; dev = torch.device(A.device); os.makedirs(A.out_dir, exist_ok=True)
CFG = json.load(open(A.config))
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def gpuq():
    try: return subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=timestamp,clocks.sm,clocks.mem,pstate,power.draw,temperature.gpu,utilization.gpu,memory.used', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
    except Exception as e: return repr(e)
def gpus_all():
    try: return subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().splitlines()
    except Exception as e: return [repr(e)]
sync = lambda: torch.cuda.synchronize(dev)
paths = [l.strip() for l in open(A.list) if l.strip()]; IM = [cv2.imread(p) for p in paths]
assert len(IM) == 300 and all(x is not None for x in IM), f'이미지 로드 실패 또는 수 불일치: {len(IM)}'
BASE = ['Detector-Default', 'V-in', 'C+V-in', 'V-ext', 'C+V-ext']; PERMS = [tuple(BASE[k:] + BASE[:k]) for k in range(5)] + [tuple(reversed(BASE))]
env = dict(tag=A.tag, start=time.strftime('%Y-%m-%dT%H:%M:%S'), gpu=torch.cuda.get_device_name(dev), torch=torch.__version__, ultralytics=ultralytics.__version__,
           cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), python=platform.python_version(), host=platform.node(), cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES', ''),
           loadavg_start=os.getloadavg(), gpus_start=gpus_all(), gpu0_start=gpuq(), n_images=len(IM), list_md5=md5(A.list), reps=A.reps, order_per_rep=[list(PERMS[k % len(PERMS)]) for k in range(A.reps)],
           config=A.config, config_md5=md5(A.config), script_md5=md5(os.path.abspath(__file__)),
           protocol='ch11 r6 (= r5 design + V-in/C+V-in): preloaded images, batch 1, FP32, cudnn.benchmark off, conf 0.25, NMS IoU 0.7, imgsz 640, max_det 300; full warm-up (all 300 images x 3 pipelines, untimed); '
                    'K reps, pipeline order rotated per rep over the 6 permutations, pipelines interleaved per image; cuda.synchronize before/after each stage; GPU clocks sampled outside timed region')
busy = [s for s in env['gpus_start'] if s.count(',') >= 2 and int(s.split(',')[1].strip().rstrip(' %') or 0) > 5]
if busy: print('WARN 다른 GPU 사용 중 → 이 측정은 개발용으로만:', busy)
DET_KW = dict(conf=0.25, iou=0.7, imgsz=640, max_det=300, half=False, verbose=False, device=A.device)
per, meta, gpulog = [], {}, []
for E in CFG['entries']:
    name = E['name']; dp, vpi, vpe = E['detector_ckpt'], E['verifier_in_ckpt'], E['verifier_ext_ckpt']
    chk = dict(det_md5=md5(dp)[:8] == E['detector_md5'], vin_md5=md5(vpi)[:8] == E['verifier_in_md5'], vext_md5=md5(vpe)[:8] == E['verifier_ext_md5']); assert all(chk.values()), (name, chk)
    model = YOLO(dp); cki = torch.load(vpi, map_location='cpu', weights_only=False); cke = torch.load(vpe, map_location='cpu', weights_only=False)
    neti, _ = build_model(cki['backbone']); neti.load_state_dict(cki['state']); neti.to(dev).eval(); nete, _ = build_model(cke['backbone']); nete.load_state_dict(cke['state']); nete.to(dev).eval()
    assert cki['ratio'] == cke['ratio'] and cki['cond'] == cke['cond']; ck = cke; NET = {'V-in': neti, 'C+V-in': neti, 'V-ext': nete, 'C+V-ext': nete}
    tD = float(E['t_D'])
    meta[name] = dict(run=E['run'], checks=chk, t_D=tD, Vin=E['Vin'], CVin=E['CVin'], Vext=E['Vext'], CVext=E['CVext'], detector_ckpt=dp, verifier_in_ckpt=vpi, verifier_ext_ckpt=vpe, detector_md5=md5(dp), verifier_in_md5=md5(vpi), verifier_ext_md5=md5(vpe),
                      backbone=ck['backbone'], crop_ratio=ck['ratio'], cond=ck['cond'], params_detector=int(sum(p.numel() for p in model.model.parameters())), params_verifier_in=count_params(neti), params_verifier_ext=count_params(nete))
    def det_step(img):
        sync(); t0 = time.perf_counter(); r = model.predict(img, **DET_KW)[0]
        xy, c = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(); sync()
        return xy, c, (time.perf_counter() - t0) * 1e3
    def ver_step(img, xy, c, ud, t, T, net):
        H, W = img.shape[:2]; surv = c >= tD; band = np.where(surv & (c >= 0.25) & (c < ud))[0]; keep = surv.copy()
        t0 = time.perf_counter()
        xs = [to_input(make_crop(img, g['after']), g['resized'], ck['cond']) for g in (crop_geom([float(v) for v in xy[i]], ck['ratio'], W, H) for i in band)]
        t1 = time.perf_counter(); v = None
        if xs:
            with torch.no_grad(): v = torch.sigmoid(net(torch.stack(xs).to(dev)).squeeze(1)).cpu().numpy()
        sync(); t2 = time.perf_counter()
        if xs:
            cc = c[band].astype(np.float64); sc = (np.asarray(calibrate(cc, T)) if T is not None else cc) * v; keep[band] = sc >= t
        t3 = time.perf_counter()
        return len(band), int(keep.sum()), (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3
    PIPE = {'Detector-Default': None, 'V-in': E['Vin'], 'C+V-in': E['CVin'], 'V-ext': E['Vext'], 'C+V-ext': E['CVext']}
    def run_pipe(pipe, img):
        xy, c, td = det_step(img); P = PIPE[pipe]
        if P is None: return dict(n_det=len(c), n_calls=0, n_keep=len(c), t_det=td, t_crop=0., t_ver=0., t_fuse=0.)
        nb, nk, tc, tv, tf = ver_step(img, xy, c, P['u_d'], P['t'], P['T'], NET[pipe])
        return dict(n_det=len(c), n_calls=nb, n_keep=nk, t_det=td, t_crop=tc, t_ver=tv, t_fuse=tf)
    # 1) 준비 실행: 전 이미지 × 3 파이프라인, 미계측
    gpulog.append(dict(name=name, rep=-1, i=-1, stage='warmup_start', q=gpuq()))
    for pipe in PIPE:
        for img in IM: run_pipe(pipe, img)
    gpulog.append(dict(name=name, rep=-1, i=300, stage='warmup_end', q=gpuq()))
    # 2) 계측
    for k in range(A.reps):
        order = PERMS[k % len(PERMS)]
        gpulog.append(dict(name=name, rep=k, i=0, stage='rep_start', q=gpuq()))
        for i, img in enumerate(IM):
            if i and i % 50 == 0: gpulog.append(dict(name=name, rep=k, i=i, stage='mid', q=gpuq()))
            for pos, pipe in enumerate(order):
                r = run_pipe(pipe, img); r.update(name=name, rep=k, order='>'.join(order), pos=pos, pipeline=pipe, i=i); per.append(r)
        gpulog.append(dict(name=name, rep=k, i=300, stage='rep_end', q=gpuq()))
        print(f'{name} rep {k} order {order} done', flush=True)
    del model, neti, nete; torch.cuda.empty_cache()
env.update(end=time.strftime('%Y-%m-%dT%H:%M:%S'), loadavg_end=os.getloadavg(), gpus_end=gpus_all(), gpu0_end=gpuq())
D = pd.DataFrame(per); D['t_total'] = D[['t_det', 't_crop', 't_ver', 't_fuse']].sum(axis=1); D['t_add'] = D[['t_crop', 't_ver', 't_fuse']].sum(axis=1)
D = D[['name', 'rep', 'order', 'pos', 'pipeline', 'i', 'n_det', 'n_calls', 'n_keep', 't_det', 't_crop', 't_ver', 't_fuse', 't_add', 't_total']]
D.to_csv(f'{A.out_dir}/latency_per_image_{A.tag}.csv', index=False)
G = pd.DataFrame(gpulog); G.to_csv(f'{A.out_dir}/latency_gpulog_{A.tag}.csv', index=False)
rows = []
for (name, rep, pipe), g in D.groupby(['name', 'rep', 'pipeline'], sort=False):
    rows.append(dict(name=name, run=meta[name]['run'], rep=rep, pipeline=pipe, n_images=len(g), ms_mean=g.t_total.mean(), ms_sd=g.t_total.std(ddof=1), ms_median=g.t_total.median(), ms_p95=g.t_total.quantile(.95),
                     ms_det_mean=g.t_det.mean(), ms_det_median=g.t_det.median(), add_mean=g.t_add.mean(), add_median=g.t_add.median(), add_p95=g.t_add.quantile(.95),
                     n_called_images=int((g.n_calls > 0).sum()), calls_total=int(g.n_calls.sum()), n_det_total=int(g.n_det.sum())))
S = pd.DataFrame(rows); S.to_csv(f'{A.out_dir}/latency_summary_{A.tag}.csv', index=False)
json.dump(dict(env=env, meta=meta, summary=S.to_dict('records'), protocol='ch11_r5'), open(f'{A.out_dir}/latency_{A.tag}.json', 'w'), ensure_ascii=False, indent=1, default=float)
pd.set_option('display.width', 250)
print(S.round(3).to_string(index=False))
print('checks:', {n: m['checks'] for n, m in meta.items()}, '| GPU busy at start:', bool(busy), '->', f'{A.out_dir}/latency_{A.tag}.json')
