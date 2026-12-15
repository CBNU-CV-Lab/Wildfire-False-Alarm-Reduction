#!/usr/bin/env python
"""7장 verifier 공통 모듈 (지시서 0917 7장 · 문서 38 §3-2). v2 — 7장 원문(7.2.2~7.2.7, 7.3.1, 7.4.x) 대조 후 개정.
crop 기하: w_r=r·w, h_r=r·h, 중심 고정, 경계 clip(padding 금지) → 224×224 resize(s_x=224/W_crop, s_y=224/H_crop) → B̂ (7.2.2~7.2.3)
입력 조건(7.2.4~7.2.5): Full-context = 원본 / Masked-context = B̂ 바깥을 ImageNet 채널 평균으로 / Context-only = B̂ 안을 평균으로.
  순서 Resize → Masking → Normalization. 파일은 공통 crop 1개, masking은 로더에서 B̂로 적용(7.2.6 "저장하면"은 선택 사항).
원문 미규정 → 우리 결정(문서 39 기록): 증강 없음 / 손실 = 평균 BCE(불균형은 sampler 담당) / weight_decay 0 / B̂ 마스크 경계 = 반올림 정수 픽셀.
"""
import json, os, numpy as np, cv2, torch, torch.nn as nn
from torchvision import models

IMNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
RES = 224
CONDS = ('full', 'masked', 'ctxonly')
COND_LABEL = {'full': 'Full-context', 'masked': 'Masked-context', 'ctxonly': 'Context-only'}   # 7.2.7 input_condition 값
COND_FILE = {'full': 'full', 'masked': 'masked', 'ctxonly': 'contextonly'}                     # 7.6.1 파일명 토큰
LABEL2COND = {v: k for k, v in COND_LABEL.items()}
BACKBONES = {  # key: (ctor, ImageNet-1K 고정 초기 가중치, 7.6.1 파일명 토큰)
    'effb0': (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1, 'EfficientNetB0'),
    'r18':   (models.resnet18,        models.ResNet18_Weights.IMAGENET1K_V1,        'ResNet18'),
    'mnv3s': (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.IMAGENET1K_V1, 'MobileNetV3Small'),
    # 탐색용(지시서 외, 용량 상한 확인): 7.3.1 후보 아님 — 순위·Q* 선택에 사용 금지
    'effb3': (models.efficientnet_b3, models.EfficientNet_B3_Weights.IMAGENET1K_V1, 'EfficientNetB3'),
    'r50':   (models.resnet50,        models.ResNet50_Weights.IMAGENET1K_V1,        'ResNet50'),
    'cnxt':  (models.convnext_tiny,   models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,   'ConvNeXtTiny'),
}
DETS = ('YOLOv8n', 'WAE-YOLO')
# 7.2.7 14필드(순서 그대로) + 학습·평가 편의 열(추가 허용: 7.1.1 "최소한")
CROP_FIELDS = ['crop_id', 'detection_id', 'detector', 'detector_seed', 'split', 'crop_ratio',
               'crop_bbox_before_clipping', 'crop_bbox_after_clipping', 'detector_bbox_in_crop', 'detector_bbox_after_resize',
               'verifier_input_resolution', 'input_condition', 'crop_path', 'verifier_label',
               'pred_class', 'detector_confidence', 'TP_FP', 'FP_type', 'clipped', 'image_id']
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.JPG', '.PNG')


def parse_bbox(s):
    return [float(v) for v in json.loads(s)]


def find_image(img_root, image_id):
    for e in IMG_EXTS:
        p = os.path.join(img_root, image_id + e)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f'{image_id} not under {img_root}')


def crop_geom(box, r, W, H):
    """7.2.2~7.2.3. box=[x1,y1,x2,y2] px → dict(before, after(int), in_crop(B'), resized(B̂), clipped)"""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    before = (cx - r * w / 2, cy - r * h / 2, cx + r * w / 2, cy + r * h / 2)
    clipped = int(before[0] < 0 or before[1] < 0 or before[2] > W or before[3] > H)
    gx1, gy1, gx2, gy2 = max(0.0, before[0]), max(0.0, before[1]), min(float(W), before[2]), min(float(H), before[3])
    ix1, iy1 = int(np.floor(gx1)), int(np.floor(gy1))
    ix2, iy2 = max(int(np.ceil(gx2)), ix1 + 1), max(int(np.ceil(gy2)), iy1 + 1)
    in_crop = (x1 - ix1, y1 - iy1, x2 - ix1, y2 - iy1)                       # B' (crop 내부 좌표)
    sx, sy = RES / (ix2 - ix1), RES / (iy2 - iy1)
    resized = tuple(min(RES, max(0.0, v)) for v in (in_crop[0] * sx, in_crop[1] * sy, in_crop[2] * sx, in_crop[3] * sy))   # B̂
    return dict(before=before, after=(ix1, iy1, ix2, iy2), in_crop=in_crop, resized=resized, clipped=clipped)


def make_crop(img_bgr, win):
    x1, y1, x2, y2 = win
    return cv2.resize(img_bgr[y1:y2, x1:x2], (RES, RES), interpolation=cv2.INTER_AREA)


def to_input(crop_bgr, bhat, cond):
    """224 BGR uint8 → float CHW tensor. Resize(완료) → Masking(7.2.5, B̂ 기준) → Normalization."""
    x = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if cond != 'full':
        bx1, by1, bx2, by2 = [int(round(v)) for v in bhat]
        m = np.zeros((RES, RES), bool); m[by1:max(by2, by1 + 1), bx1:max(bx2, bx1 + 1)] = True
        if cond == 'masked':
            x[~m] = IMNET_MEAN      # Masked-context: box 바깥을 채널 평균으로
        elif cond == 'ctxonly':
            x[m] = IMNET_MEAN       # Context-only: box 안을 채널 평균으로
        else:
            raise ValueError(cond)
    x = (x - IMNET_MEAN) / IMNET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def build_model(backbone):
    ctor, weights, _ = BACKBONES[backbone]
    net = ctor(weights=weights)
    if backbone in ('r18', 'r50'):
        net.fc = nn.Linear(net.fc.in_features, 1)
    else:
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 1)
    return net, str(weights)


def count_params(net):
    return int(sum(p.numel() for p in net.parameters()))


def ckpt_name(det, seed, backbone, ratio, cond, mmdd, version):
    """7.6.1 예시 YOLOv8n_seed0_ResNet18_crop1.5_full_0915_v1.pt"""
    return f"{det}_seed{seed}_{BACKBONES[backbone][2]}_crop{ratio:.1f}_{COND_FILE[cond]}_{mmdd}_v{version}.pt"


def load_crop_manifest(path, cond):
    """crop manifest(3행/detection) → 해당 입력조건 행만. detection_id 유일성 확인."""
    import pandas as pd
    cm = pd.read_csv(path, dtype={'FP_type': str})
    cm = cm[cm.input_condition == COND_LABEL[cond]].reset_index(drop=True)
    assert len(cm) and cm.detection_id.is_unique, f'{path}: {COND_LABEL[cond]} 행 {len(cm)}, unique={cm.detection_id.is_unique}'
    return cm


class CropDS(torch.utils.data.Dataset):
    """crop manifest 행 → (입력 텐서, verifier_label, group). group = pred_class × TP/FP (7.1.5 4그룹)"""
    GROUPS = {('Fire', 'TP'): 0, ('Fire', 'FP'): 1, ('Smoke', 'TP'): 2, ('Smoke', 'FP'): 3}
    GROUP_NAMES = ['Fire_TP', 'Fire_FP', 'Smoke_TP', 'Smoke_FP']

    def __init__(self, df, cond):
        self.df = df.reset_index(drop=True); self.cond = cond
        self.g = np.array([self.GROUPS[(c, t)] for c, t in zip(self.df.pred_class, self.df.TP_FP)])
        self.y = self.df.verifier_label.astype(np.float32).values
        self.bh = [json.loads(b) for b in self.df.detector_bbox_after_resize]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        img = cv2.imread(self.df.crop_path[i])
        if img is None:
            raise FileNotFoundError(self.df.crop_path[i])
        return to_input(img, self.bh[i], self.cond), self.y[i], self.g[i]
