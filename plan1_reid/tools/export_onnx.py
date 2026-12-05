"""torchreid OSNet → ONNX (동적 배치). torch가 있는 곳(Jetson 또는 PC)에서 실행.

    pip install torchreid==0.2.5  (또는 git+https://github.com/KaiyangZhou/deep-person-reid)
    # Model Zoo에서 받은 가중치 (예: osnet_x1_0_msmt17 / osnet_ain_x1_0_msmt17 .pth)
    python plan1_reid/tools/export_onnx.py --arch osnet_x1_0 --weights models/osnet_x1_0_msmt17.pth \
        --out models/osnet_x1_0_msmt17.onnx

가중치를 주지 않으면 ImageNet 사전학습(ReID 미학습)으로 export — 비교 실험용으로만 사용.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="osnet_x1_0",
                    help="osnet_x1_0 | osnet_x0_5 | osnet_x0_25 | osnet_ain_x1_0 ...")
    ap.add_argument("--weights", help="ReID 학습 가중치 .pth (Market1501/MSMT17)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    import torch
    try:  # GitHub 원본 패키지 구조
        from torchreid import models as reid_models
        from torchreid.utils import load_pretrained_weights
    except ImportError:  # PyPI torchreid 0.2.5 구조 (torchreid.reid.*)
        from torchreid.reid import models as reid_models
        from torchreid.reid.utils import load_pretrained_weights

    model = reid_models.build_model(name=args.arch, num_classes=1000, pretrained=args.weights is None)
    if args.weights:
        load_pretrained_weights(model, args.weights)
    model.eval()  # eval 모드 forward = 분류 헤드 이전 특징 벡터 반환

    dummy = torch.randn(1, 3, args.height, args.width)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    kw = dict(input_names=["images"], output_names=["features"],
              dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}}, opset_version=args.opset)
    try:
        torch.onnx.export(model, dummy, args.out, dynamo=False, **kw)  # torch ≥2.5: 기존(TorchScript) 내보내기 사용
    except TypeError:
        torch.onnx.export(model, dummy, args.out, **kw)
    with torch.no_grad():
        ref = model(torch.randn(4, 3, args.height, args.width))
    print(f"saved {args.out}  (input Nx3x{args.height}x{args.width}, feature dim {ref.shape[-1]})")
    _verify(args.out, model, args.height, args.width)


def _verify(path: str, model, h: int, w: int) -> None:
    """PyTorch 출력 vs ONNX(onnxruntime) 출력 비교 — 변환 오류 조기 발견."""
    try:
        import numpy as np
        import onnxruntime as ort
        import torch
    except ImportError:
        print("(onnxruntime 없음 — 검증 생략)")
        return
    x = torch.randn(3, 3, h, w)
    with torch.no_grad():
        ref = model(x).numpy()
    out = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"images": x.numpy()})[0]
    cos = (ref * out).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(out, axis=1))
    print(f"verify: max|diff|={np.abs(ref - out).max():.2e}  cos={cos.min():.6f} (batch 3, dynamic OK)")


if __name__ == "__main__":
    main()
