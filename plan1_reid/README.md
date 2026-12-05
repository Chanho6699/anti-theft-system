# 1안 — 경량(옷 색) + 상위 판정(ReID 임베딩)

**아이디어**: 사람 재식별(ReID) 모델은 "같은 사람의 다른 시점/조명" 은 가깝게, "다른 사람" 은 멀게 학습돼 있다.
옷 색이 같아도 무늬·로고·옷 종류·소지품 차이를 임베딩이 반영한다 (T2~T4). 머리 영역은 회색으로 가려 옷차림만 쓰게 한다.

- 판정: `score = mean_t max_o cos(반출자_t, 주인_o)` — 주인 갤러리(정면·뒷모습 포함) 중 가장 닮은 장면과 비교 → N1에 강함
- `score ≥ sim_owner` → OWNER, `≤ sim_theft` → THEFT, 사이 → UNKNOWN (부분 점수)
- 비용: 1회 호출 = crop 최대 8장 한 배치 → Jetson TensorRT FP16 기준 수 ms 예상 (`bench-heavy`로 실측)

## 모델 준비 (택1)

### A. OSNet (torchreid, 권장 — 가볍고 MSMT17/Market1501 사전학습 가중치 제공)
1. torchreid Model Zoo에서 `osnet_x1_0` (또는 `osnet_ain_x1_0`) **MSMT17** 학습 가중치 `.pth` 를 받아 `models/` 에 둔다.
2. ONNX 변환 (torch가 있는 곳, Jetson 가능):
   ```bash
   pip install torchreid   # 또는 git+https://github.com/KaiyangZhou/deep-person-reid
   python plan1_reid/tools/export_onnx.py --arch osnet_x1_0 --weights models/osnet_x1_0_msmt17.pth \
       --out models/osnet_x1_0_msmt17.onnx
   ```
3. TensorRT 엔진 (Jetson에서):
   ```bash
   bash plan1_reid/tools/build_engine.sh models/osnet_x1_0_msmt17.onnx   # → models/osnet_x1_0_msmt17_fp16.engine
   ```

### B. NVIDIA TAO ReIdentificationNet (ResNet50, Market1501 + AI City, ONNX 배포본)
NGC 카탈로그 `nvidia/tao/reidentificationnet` 의 `deployable` ONNX를 받아 B-3처럼 엔진을 만들고,
`config.yaml` 의 `heavy.model` 을 바꾼다. 입력 256×128, ImageNet 정규화(기본값 그대로).

## 백엔드
`heavy.backend`: `tensorrt`(Jetson 권장) · `onnxruntime`(TensorRT/CUDA EP 자동) · `opencv`(노트북 CPU 확인용)

```powershell
# 노트북에서 ONNX로 로직 확인
python -m plan1_reid.run --set heavy.backend=opencv --set heavy.model=models/osnet_x1_0_msmt17.onnx `
    --set detector.backend=cache offline inputs --labels inputs/labels.csv
```

## 임계값 보정 (dev 클립)
`outputs/.../clips/*.json` 의 `heavy.score` 를 OWNER/THEFT 클립별로 모아 두 분포 사이에 `sim_owner`/`sim_theft` 를 둔다.
파인튜닝(선택): 팀 dev 클립의 주인/반출자 crop 쌍으로 triplet loss 소량 학습 → 사전학습 그대로와 ablation 비교.
