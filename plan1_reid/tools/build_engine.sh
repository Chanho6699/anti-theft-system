#!/bin/bash
# ONNX → TensorRT FP16 엔진 (Jetson에서 실행. 엔진은 기기/TensorRT 버전마다 따로 빌드해야 한다)
#   사용: bash plan1_reid/tools/build_engine.sh models/osnet_x1_0_msmt17.onnx [H] [W] [MAX_BATCH]
set -euo pipefail
ONNX=$1; H=${2:-256}; W=${3:-128}; B=${4:-16}
ENGINE=${ONNX%.onnx}_fp16.engine
TRTEXEC=$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)
INPUT=$(python3 -c "import onnx,sys; print(onnx.load(sys.argv[1]).graph.input[0].name)" "$ONNX" 2>/dev/null || echo images)

"$TRTEXEC" --onnx="$ONNX" --saveEngine="$ENGINE" --fp16 \
  --minShapes=${INPUT}:1x3x${H}x${W} --optShapes=${INPUT}:8x3x${H}x${W} --maxShapes=${INPUT}:${B}x3x${H}x${W}
echo "→ $ENGINE"
