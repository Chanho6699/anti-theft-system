#!/bin/bash
# 도난감지 시스템 — Jetson 처음 설치 (인터넷 연결된 Jetson Orin Nano / JetPack 6.x)
#
#   cd ~/theft_system && bash setup_jetson.sh
#
# 하는 일 (이미 된 단계는 건너뜀 — 여러 번 실행해도 안전):
#   1) Python 환경  ~/venvs/theft  (Jetson용 torch 2.9.1 + ultralytics 등)
#   2) 사람 인식 모델  models/yolo11n_384x640.engine  (이 보드에서 직접 변환, 약 5–10분)
#   3) llama.cpp 서버  ~/llama.cpp  (CUDA 빌드, 약 20–30분)
#   4) 옷 특징 질문 모델  ~/models/*.gguf  (약 4 GB 다운로드)
#   5) 점검  ./theft check
#
# sudo는 쓰지 않는다 (사용자 폴더에만 설치).
# 인터넷이 없는 보드: 노트북에서 받은 파일을 옮긴 뒤  WHEELS=~/wheels bash setup_jetson.sh  (docs/SETUP.md '인터넷 없는 보드')
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
ROOT=$(pwd)
export PYTHONNOUSERSITE=1          # ~/.local 패키지가 섞이지 않게

VENV=${THEFT_VENV:-$HOME/venvs/theft}
PY=$VENV/bin/python
LLAMA_DIR=${LLAMA_DIR:-$HOME/llama.cpp}
LLAMA_COMMIT=785322d17             # 실험에 쓴 버전 (build 12033)
MODEL_DIR=${MODEL_DIR:-$HOME/models}
HF=https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main
TORCH_INDEX=https://pypi.jetson-ai-lab.io/jp6/cu126/+simple/
WHEELS=${WHEELS:-}                 # 인터넷 없는 보드: 노트북에서 받은 패키지 파일(.whl) 폴더

B=$'\e[1m'; G=$'\e[32m'; R=$'\e[31m'; Y=$'\e[33m'; N=$'\e[0m'
[ -t 1 ] || { B=; G=; R=; Y=; N=; }
step() { echo; echo "${B}[$1] $2${N}"; }
ok()   { echo "  ${G}✔${N} $*"; }
warn() { echo "  ${Y}!${N} $*"; }
die()  { echo "  ${R}✘ $*${N}"; exit 1; }

# ---------------------------------------------------------------- 0. 보드 확인
step 0 "보드 확인"
[ "$(uname -m)" = aarch64 ] || die "Jetson(aarch64)에서 실행하세요"
if [ -f /etc/nv_tegra_release ]; then
  ok "Jetson $(head -1 /etc/nv_tegra_release | cut -d, -f1-2 | sed 's/^# //')"
  grep -q "R36" /etc/nv_tegra_release || warn "JetPack 6(R36)이 아닙니다 — torch 설치가 실패할 수 있습니다"
fi
NVCC=/usr/local/cuda/bin/nvcc
[ -x "$NVCC" ] || die "CUDA가 없습니다 ($NVCC). JetPack을 설치하세요"
ok "CUDA $("$NVCC" --version | grep -o 'release [0-9.]*')"
python3 -c "import tensorrt" 2>/dev/null && ok "TensorRT $(python3 -c 'import tensorrt;print(tensorrt.__version__)')" \
  || die "TensorRT 파이썬 모듈이 없습니다 (JetPack 기본 포함). sudo apt install python3-libnvinfer"
ONLINE=1
curl -s -m 8 -o /dev/null https://pypi.org/simple/ || ONLINE=0
[ $ONLINE = 1 ] && ok "인터넷 연결됨" || warn "인터넷 없음 — 이미 설치된 단계만 확인합니다 (docs/SETUP.md '인터넷 없는 보드')"
need_net() { [ $ONLINE = 1 ] || die "$1 에 인터넷이 필요합니다 — docs/SETUP.md '인터넷 없는 보드' 참고"; }
if [ -n "$WHEELS" ]; then
  [ -d "$WHEELS" ] || die "WHEELS 폴더가 없습니다: $WHEELS"
  ok "패키지 파일 폴더 사용: $WHEELS (인터넷 없이 설치)"
  PIP_SRC=(--no-index --find-links "$WHEELS")
else
  PIP_SRC=()
fi
pip_ok() { [ -n "$WHEELS" ] || need_net "$1"; }

# ---------------------------------------------------------------- 1. Python 환경
step 1 "Python 환경 ($VENV)"
if [ ! -x "$PY" ]; then
  mkdir -p "$(dirname "$VENV")"
  # --system-site-packages: JetPack의 TensorRT 모듈을 그대로 쓰기 위해
  if ! python3 -m venv --system-site-packages "$VENV" >/dev/null 2>&1; then
    warn "python3-venv(ensurepip)가 없어 pip 없이 만든 뒤 pip를 따로 설치합니다"
    rm -rf "$VENV"
    python3 -m venv --without-pip --system-site-packages "$VENV"
    if [ -n "$WHEELS" ]; then          # pip 패키지 파일 안의 pip로 pip 자신을 설치
      PIPWHL=$(ls "$WHEELS"/pip-*.whl 2>/dev/null | head -1)
      [ -n "$PIPWHL" ] || die "$WHEELS 에 pip-*.whl 이 없습니다"
      "$PY" "$PIPWHL/pip" install -q --no-index "$PIPWHL"
    else
      need_net "pip 설치"
      curl -sSL https://bootstrap.pypa.io/get-pip.py | "$PY" - -q
    fi
  fi
  ok "만듦"
else
  ok "있음"
fi
if "$PY" -W ignore -c "import torch, torchvision, cv2, lap, yaml, matplotlib.pyplot; from ultralytics import YOLO; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  ok "패키지 설치됨 (torch $("$PY" -c 'import torch;print(torch.__version__)'), CUDA 사용 가능)"
else
  pip_ok "패키지 설치"
  # torch는 PyPI가 아니라 NVIDIA Jetson용 빌드를 받아야 GPU가 잡힌다
  if [ -n "$WHEELS" ]; then TORCH_SRC=("${PIP_SRC[@]}")
  else TORCH_SRC=(--index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple); fi
  "$PY" -m pip install -q "${TORCH_SRC[@]}" torch==2.9.1 torchvision==0.24.1
  # libcudss만 필요 — 의존 패키지(cuBLAS 등)는 JetPack 것을 쓰므로 받지 않는다
  "$PY" -m pip install -q "${PIP_SRC[@]}" --no-deps "nvidia-cudss-cu12<1"
  "$PY" -m pip install -q "${PIP_SRC[@]}" -r requirements-jetson.txt
  # torch 2.9.1 Jetson 빌드는 libcudss.so.0 을 torch/lib 에서 찾는다
  SP=$("$PY" -c "import site;print(site.getsitepackages()[0])")
  if [ -f "$SP/nvidia/cu12/lib/libcudss.so.0" ] && [ ! -e "$SP/torch/lib/libcudss.so.0" ]; then
    ln -s "$SP/nvidia/cu12/lib/libcudss.so.0" "$SP/torch/lib/libcudss.so.0"
  fi
  "$PY" -c "import torch; assert torch.cuda.is_available(), 'torch가 GPU를 못 찾음'" || die "torch CUDA 확인 실패"
  ok "설치 완료 (torch $("$PY" -c 'import torch;print(torch.__version__)'), CUDA 사용 가능)"
fi

# ---------------------------------------------------------------- 2. 사람 인식 모델 (TensorRT 엔진)
step 2 "사람 인식 모델 (models/yolo11n_384x640.engine)"
mkdir -p models
if [ -f models/yolo11n_384x640.engine ]; then
  ok "있음"
else
  # 엔진은 보드·TensorRT 버전마다 다르므로 반드시 이 보드에서 만든다. 16:9 입력(384x640): 정사각형 640보다 빠르고 판정 동일
  if [ ! -f models/yolo11n.pt ]; then
    need_net "YOLO 모델 다운로드 (인터넷 없는 보드: yolo11n.pt를 models/에 넣어 두세요)"
    (cd models && "$PY" -c "from ultralytics import YOLO; YOLO('yolo11n.pt')")
  fi
  cp models/yolo11n.pt models/yolo11n_384x640.pt
  echo "  변환 중 … (약 5–10분)"
  (cd models && "$PY" -W ignore -c "from ultralytics import YOLO; YOLO('yolo11n_384x640.pt').export(format='engine', imgsz=(384,640), half=True, device=0)" >/dev/null)
  [ -f models/yolo11n_384x640.engine ] || die "엔진 변환 실패"
  ok "만듦"
fi

# ---------------------------------------------------------------- 3. llama.cpp 서버
step 3 "llama.cpp 서버 ($LLAMA_DIR)"
if [ -x "$LLAMA_DIR/build/bin/llama-server" ]; then
  ok "있음 ($("$LLAMA_DIR/build/bin/llama-server" --version 2>&1 | grep -m1 version))"
else
  if [ ! -f "$LLAMA_DIR/CMakeLists.txt" ]; then   # 인터넷 없는 보드: 노트북에서 받은 소스 폴더를 ~/llama.cpp 에 옮겨 두면 다운로드 생략
    need_net "llama.cpp 다운로드"
    git clone -q https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
  fi
  [ -d "$LLAMA_DIR/.git" ] && git -C "$LLAMA_DIR" checkout -q "$LLAMA_COMMIT" 2>/dev/null || true
  CMAKE=$(command -v cmake || true)
  if [ -z "$CMAKE" ]; then           # sudo 없이: cmake를 Python 환경에 설치
    pip_ok "cmake 설치"
    "$PY" -m pip install -q "${PIP_SRC[@]}" cmake
    CMAKE=$VENV/bin/cmake
  fi
  echo "  빌드 중 … (약 20–30분)"
  "$CMAKE" -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 \
    -DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF >/dev/null
  "$CMAKE" --build "$LLAMA_DIR/build" -j"$(nproc)" --target llama-server >/dev/null
  [ -x "$LLAMA_DIR/build/bin/llama-server" ] || die "llama.cpp 빌드 실패"
  ok "빌드 완료"
fi

# ---------------------------------------------------------------- 4. 옷 특징 질문 모델 (Gemma-4-E2B)
step 4 "옷 특징 질문 모델 ($MODEL_DIR)"
mkdir -p "$MODEL_DIR"
fetch() {   # 이름 크기(바이트)
  local f=$MODEL_DIR/$1
  if [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$2" ]; then ok "$1 있음"; return; fi
  need_net "$1 다운로드 (인터넷 없는 보드: $MODEL_DIR 에 직접 복사)"
  echo "  $1 받는 중 … ($(( $2 / 1000000 )) MB)"
  curl -L --fail -C - -o "$f" "$HF/$1"        # 끊겨도 다시 실행하면 이어 받음
  [ "$(stat -c %s "$f")" = "$2" ] || die "$1 크기가 다릅니다 — 다시 실행하세요"
  ok "$1 받음"
}
fetch gemma-4-E2B-it-Q4_K_S.gguf 3043934304
fetch mmproj-F16.gguf 985654080

# ---------------------------------------------------------------- 5. 점검
step 5 "점검"
chmod +x theft plan2_vlm/tools/vlm_server.sh 2>/dev/null || true
bash plan2_vlm/tools/vlm_server.sh start gemma4 | sed 's/^/  /'
THEFT_PY="$PY" ./theft check || true

echo
echo "${B}설치 완료.${N} 사용법:"
echo "  ./theft run <영상 또는 폴더>        녹화 영상 판정 (폴더에 labels.csv가 있으면 채점)"
echo "  ./theft live --web                 실시간 카메라 (노트북 브라우저 http://192.168.55.1:8765)"
