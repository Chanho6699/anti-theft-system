# 설치 · 개발 상세 (Jetson Orin Nano Super)

> 프로젝트 소개 · 사용법 · 결과는 [README](../README.md). 이 문서는 설치(인터넷 없는 보드 포함), 개발 환경, 세부 명령, 출력 파일 형식을 다룬다.

## 단계 이름

README의 ①–④는 공지의 S0–S3에 해당한다.

```
S0 변화감지(매 프레임, CPU) ─게이트─▶ S1 사람 검출·추적(YOLO11n TensorRT) ─▶ S2 이벤트 FSM ─반출 시만─▶ S3 판정
                                                                                       경량: 옷 색 히스토그램
                                                                                       애매 → 상위 판정 (2안 VLM, 비교용 1안 ReID)
```

## theft_core 모듈

| 모듈 | 단계 | 역할 |
|---|---|---|
| `config.py` | - | 모든 임계값 (dataclass 기본값 → `config.yaml` → `--set`) |
| `video.py` | 입력 | 파일/웹캠 공통 프레임 소스, 파일은 `t = index / fps` (재현 가능) |
| `change.py` | **S0** | 시작 2초 중앙값 = 빈 화면, 전경 마스크 + 움직임 비율, 밝기 보정·그림자 제거 |
| `gate.py` | S0→S1 | 움직임/사람 유무로 YOLO 실행 여부 결정 (heartbeat 보장) |
| `detector.py` | **S1** | YOLO+ByteTrack / 추적 캐시 재생 / 캐시 기록 |
| `tracks.py` | S1 | track 이력(누가 언제 ROI 근처), 옷차림 crop 저장소(시간 분산 유지), 머리 마스킹 |
| `objects.py` | S2 | 정지 물체 탐지(종류·위치 하드코딩 없음), ROI 있음/없음/가림 관측 |
| `fsm.py` | **S2** | EMPTY → PLACED → OWNER_AWAY → TAKEN (→ 제자리면 취소) |
| `judge/light.py` | **S3** | 상의/하의 HSV 히스토그램 + Bhattacharyya 거리, 비대칭 게이트 |
| `judge/cascade.py` | **S3** | 실험군 B1 · P · B3 · B2 정책 |
| `judge/base.py` | S3 | 상위 판정 인터페이스 (각 안이 구현) |
| `pipeline.py` | 전체 | 프레임 처리 · 이벤트 처리 · 실험군 동시 평가 · 비용 집계 |
| `evaluate.py` | 평가 | 공지 채점 규칙(±1초, UNKNOWN 부분점수, 놓침 큰 감점), 유형별 표 |
| `viz.py` / `cli.py` | - | 오버레이(FSM 상태·판정 경로·fps), 명령행 |

## 개발 방식: 노트북에서 편집 → Jetson에서 실행

```powershell
# 0) 최초 1회: devtools/jetson.yaml 의 host · user를 자기 보드에 맞게 수정 후 SSH 키 등록
python devtools/jetson.py setup-key        # 안내되는 명령을 실행하고 비밀번호 1회 입력
python devtools/jetson.py check            # JetPack / torch(CUDA) / ultralytics / TensorRT / 카메라 확인

# 1) 코드 + 영상 전송 (영상은 크기가 바뀐 것만)
python devtools/jetson.py sync --data

# 2) Jetson에서 실행 → outputs/ 와 cache/tracks/ 를 노트북으로 자동 회수
python devtools/jetson.py run plan1_reid offline inputs --labels inputs/labels.csv --tag first
python devtools/jetson.py run plan2_vlm  offline inputs --labels inputs/labels.csv --tag first

# 3) (선택) 추적 결과 캐시 → 노트북에서 YOLO 없이 S0/S2/S3 로직을 빠르게 반복
python devtools/jetson.py run plan1_reid cache-tracks inputs
python -m plan1_reid.run --set detector.backend=cache offline inputs --labels inputs/labels.csv --policies B1

# 4) 채택안만 Jetson에 독립 설치 (최종: Jetson 단독 실행)
python devtools/jetson.py deploy plan2_vlm         # → Jetson ~/theft_system (채택안만, 노트북 없이 실행)
```

> 비용(추론 시간) 수치는 **반드시 Jetson 실행 결과**를 쓴다. 노트북 CPU 결과는 로직 확인용이다.

## Jetson 환경 설치

설치는 저장소의 `setup_jetson.sh`가 한다. 이미 된 단계는 건너뛰므로 여러 번 실행해도 안전하다. sudo는 쓰지 않는다.

| 단계 | 내용 | 시간 |
|---|---|---|
| 1 | Python 환경 `~/venvs/theft` — Jetson용 torch 2.9.1 + `requirements-jetson.txt` (버전 고정) | 약 5분 |
| 2 | `models/yolo11n_384x640.engine` — YOLO11n을 이 보드에서 TensorRT FP16 엔진으로 변환 (16:9 입력) | 약 8분 |
| 3 | `~/llama.cpp` — llama-server CUDA 빌드 (commit 785322d17, build 12033) | 약 20–30분 |
| 4 | `~/models/` — Gemma-4-E2B 모델 2개 (unsloth/gemma-4-E2B-it-GGUF) | 약 4 GB |
| 5 | VLM 서버 시작 + `./theft check` | 약 1분 |

### A. 인터넷이 되는 보드

```bash
git clone https://github.com/Chanho6699/anti-theft-system.git ~/theft_system
cd ~/theft_system
bash setup_jetson.sh
```

### B. 인터넷이 없는 보드 (대여 보드처럼)

PC에서 파일을 받아 보드로 옮긴 뒤, 같은 스크립트를 `WHEELS=` 폴더와 함께 실행한다.

**① PC (인터넷 됨, Python 3 필요) — 받기**

```bash
git clone https://github.com/Chanho6699/anti-theft-system.git theft_system
cd theft_system
mkdir -p jetson_files/wheels jetson_files/models
python -m pip download --dest jetson_files/wheels --only-binary=:all: --python-version 3.10 --implementation cp --abi cp310 --platform linux_aarch64 --platform manylinux2014_aarch64 --platform manylinux_2_17_aarch64 --platform manylinux_2_28_aarch64 --platform any --index-url https://pypi.jetson-ai-lab.io/jp6/cu126/+simple/ --extra-index-url https://pypi.org/simple torch==2.9.1 torchvision==0.24.1 -r requirements-jetson.txt pip cmake
python -m pip download --dest jetson_files/wheels --no-deps --only-binary=:all: --python-version 3.10 --platform manylinux_2_17_aarch64 "nvidia-cudss-cu12<1"
curl -L -o jetson_files/yolo11n.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
curl -L -o jetson_files/models/gemma-4-E2B-it-Q4_K_S.gguf https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_K_S.gguf
curl -L -o jetson_files/models/mmproj-F16.gguf https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/main/mmproj-F16.gguf
git -c core.autocrlf=false clone https://github.com/ggml-org/llama.cpp jetson_files/llama.cpp
git -C jetson_files/llama.cpp checkout 785322d17
```

**② PC → 보드로 복사** (USB 연결 시 보드 주소 192.168.55.1, `<아이디>`는 보드 로그인 아이디)

```bash
cd ..
scp -r theft_system <아이디>@192.168.55.1:~/
```

**③ 보드 — 파일 제자리에 두고 설치**

```bash
cd ~/theft_system
mkdir -p models ~/models
mv jetson_files/yolo11n.pt models/
mv jetson_files/models/*.gguf ~/models/
mv jetson_files/llama.cpp ~/llama.cpp
WHEELS=~/theft_system/jetson_files/wheels bash setup_jetson.sh
```

- 패키지는 `WHEELS` 폴더에서만 설치하고, YOLO · llama.cpp · Gemma는 이미 놓인 파일을 쓴다.
- 끝나면 `jetson_files/`는 지워도 된다.

### 참고: 설치 시 주의한 점

- **가상환경은 `--system-site-packages`로 만든다.** JetPack의 TensorRT 파이썬 모듈을 그대로 쓰기 위해서다.
- **torch는 PyPI가 아니라 Jetson용 빌드를 받는다**(jetson-ai-lab cu126). PyPI torch는 GPU를 못 쓴다.
- **torch 2.9.1 Jetson 빌드는 `libcudss.so.0`을 찾는다.** `nvidia-cudss-cu12`를 의존 패키지 없이 설치하고 `torch/lib`에 링크를 건다(스크립트가 처리).
- **matplotlib · numpy · opencv는 버전을 고정한다.** 보드 기본 matplotlib은 numpy 1용이라 numpy 2와 함께 쓰면 import에서 멈춘다.
- **`PYTHONNOUSERSITE=1`** — `~/.local`의 다른 실습 패키지가 섞이지 않게 한다(실행기 `theft`가 자동 설정).
- **python3-venv가 없는 보드**는 pip 없이 가상환경을 만든 뒤 pip를 따로 설치한다(스크립트가 처리).
- **YOLO 엔진은 보드마다 새로 만든다.** TensorRT 엔진은 보드와 TensorRT 버전에 묶여 있다.
  16:9(384×640) 입력: 정사각형 640은 위아래 40%가 여백 계산이라 S1이 24 → 18 ms, 판정은 같다.

| 구성 요소 | 위치 (Jetson) |
|---|---|
| Python venv | `~/venvs/theft` (torch 2.9.1 CUDA, ultralytics 8.4.118, OpenCV 5.1, numpy 2.2) |
| YOLO11n TensorRT FP16 | `<저장소>/models/yolo11n_384x640.engine` |
| OSNet-AIN ReID FP16 (1안, 비교 실험용 — 채택안 실행에는 불필요) | `<저장소>/models/osnet_ain_x1_0_msmt17_fp16.engine` ([plan1_reid/README.md](../plan1_reid/README.md)) |
| VLM (2안) | `~/llama.cpp` llama-server + `~/models/gemma-4-E2B-it-Q4_K_S.gguf` + `mmproj-F16.gguf` |

각 안의 상위 판정 상세는 [plan1_reid/README.md](../plan1_reid/README.md), [plan2_vlm/README.md](../plan2_vlm/README.md).

## 명령 (각 안 공통: `python -m plan1_reid.run ...` / `python -m plan2_vlm.run ...`)

| 명령 | 용도 |
|---|---|
| `offline <clips...> --labels L --policies B1 P B3 [B2] --tag T [--save-video]` | 실험군 비교 + 리포트 (`report.md`) |
| `sweep <clips...> --labels L --param fsm.debounce_sec --values 0.5,1,2,3` | Ablation (표 `sweep.csv` + 그래프 `sweep.png`) |
| `cache-tracks <clips...>` | YOLO 추적 결과 저장 (Jetson) |
| `eval --pred outputs/.../predictions_P.csv --labels L` | 재채점 |
| `bench-heavy -n 30` | 상위 판정 1회 비용 실측 |
| `live --camera 0 --policy P --web [--record demo.mp4]` | 실시간 데모 — 노트북 브라우저 `http://192.168.55.1:8765`에 판정을 크게 표시 (모니터가 있으면 `--show`). `--start-delay 초`(기본 5) |

공통 옵션: `--set key=value` (여러 번 가능), `--config path.yaml`.

## 출력 해석

- `predictions_<policy>.csv`: `clip_id, pred, t_take, path(fast/escalate/light_forced/track/no_event), heavy_calls, yolo_runs, total_ms`
- `clips/<clip>.json`: 이벤트 로그(placed / owner_away / taken / returned), 경량 거리·플래그, 상위 판정 점수·지연
- `report.md`: 실험군 비교표 · 유형별 정확도 · 클립별 결과 (보고서에 그대로 사용)
