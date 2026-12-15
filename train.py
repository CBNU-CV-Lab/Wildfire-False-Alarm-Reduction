import argparse
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--device', default=0, type=int)
    p.add_argument('--seed', default=0, type=int)
    p.add_argument('--model', default='ultralytics/cfg/models/v8/yolov8-waam.yaml')
    args = p.parse_args()

    # 하이퍼파라미터 고정 (Stage 1~5 공통, 변경 금지)
    model = YOLO(args.model)
    model.train(
        data=args.data,
        imgsz=640,
        epochs=200,
        batch=16,
        optimizer='SGD',
        lr0=0.01,
        weight_decay=0.0005,
        patience=30,
        device=args.device,
        seed=args.seed,
        project='runs',
        name=args.name,
        verbose=True,
    )

if __name__ == '__main__':
    main()
