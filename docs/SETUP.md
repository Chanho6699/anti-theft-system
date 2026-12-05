# 설치 · 개발 상세 (Jetson Orin Nano Super)

> 프로젝트 소개와 사용법은 [README](../README.md). 이 문서는 설치 · 개발 환경 · 명령 옵션의 상세 기록이다.

책상에 놓인 물건이 사라졌을 때 **주인이 가져갔는지(OWNER) / 다른 사람이 가져갔는지(THEFT)** 를
카메라 1대 + Jetson만으로 판정한다. 가벼운 단계가 먼저 거르고 필요할 때만 무거운 단계를 부르는 **Cascade** 구조.

```
S0 변화감지(매 프레임, CPU) ─게이트─▶ S1 사람 검출·추적(YOLO11n TensorRT) ─▶ S2 이벤트 FSM ─반출 시만─▶ S3 판정
                                                                                       경량: 옷 색 히스토그램
                                                                                       애매 → 상위 판정 (1안 ReID / 2안 VLM)
```

## 빠른 실행 (Jetson 단독 — 채택안 2안)

설치 위치 `~/theft_system` (노트북 없이 Jetson만으로 동작). 실행기 `theft` 하나로 쓴다:

```bash
cd ~/theft_system
./theft                              # 사용법
./theft check                        # 환경 점검 (Python · 모델 · 카메라 · VLM 서버)
./theft run <영상 또는 폴더>          # 도난 판정 — 이벤트 타임라인 · 최종 판정 · 처리 시간
                                     #   폴더에 labels.csv 가 있으면 정답 비교 + 실험군(B1/P/B3) 채점
./theft live --show                  # 웹캠 실시간 데모 (FSM 상태 · 판정 경로 · fps), --record demo.mp4 로 녹화
./theft demo <영상>                  # 영상을 실제 속도로 재생하며 데모 화면 녹화 → outputs/demo/
```

- 상위 판정(VLM) 서버는 `run`·`live`·`demo`가 자동으로 켠다 (처음 한 번 약 30초). 직접 관리: `./theft vlm start|stop|status`
- 결과: `outputs/plan2_vlm/<시각>/answers.csv` — `labels.csv`와 같은 형식(`clip_id,type,answer,t_take`)
- 설치·갱신 (노트북에서): `python devtools/jetson.py deploy plan2_vlm`

## 평가자용: 다른 영상 폴더로 채점하기

공지 p15: 각 팀 데이터셋이 다른 팀의 test 세트가 된다. 폴더 하나에 `cNNN_<유형>_on.mp4`와 `labels.csv`만 있으면 된다.

```bash
cd ~/theft_system
./theft check                                  # 환경 점검 (모델 · VLM 서버 · 카메라)
./theft run /path/to/team_clips                # 실험군 B1 · P · B3 동시 평가 + 채점
./theft run /path/to/team_clips --policies P   # 채택안 P만 (빠름)
./theft run /path/to/clip.mp4                  # 영상 1개: 이벤트 타임라인 + 최종 판정
```

- 결과: `outputs/plan2_vlm/<시각>/`
  - `answers.csv`: `labels.csv`와 같은 형식의 예측 (`clip_id,type,answer,t_take` — answer에 UNKNOWN 포함)
  - `report.md`: 실험군 비교표 · 유형별 결과 · 클립별 결과
  - `predictions_<P|B1|B3>.csv`: 판정 경로(fast / escalate / track / no_event), 상위 판정 호출 수, 처리 시간
- 라벨 형식: 공지 p15. `type`은 `N1a`처럼 접미사가 붙어도 앞의 `T1`–`N5`로 묶어 집계한다. `t_take`가 `-`이면 반출 없음.
- 채점: THEFT는 ±1 s 안일 때만 정답. 점수 가중치는 공지에 숫자가 없어 `ScoreCfg`(정답 1 · 보류 0.5 · 오경보 0 · 놓침 −0.5)로 정했다.
- 입력 가정: 고정 카메라, 시작 2초 이상 빈 화면(공지는 3초 이상), 1280×720. 물건 위치·종류는 입력받지 않는다.
- 설정 바꿔 보기: `./theft run <폴더> --set light.t_high=0.45 --set fsm.debounce_sec=1.0` (모든 값은 `theft_core/config.py`·`plan2_vlm/config.yaml`에 근거와 함께 있음)

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `theft_core/` | **공통 파이프라인** — 1안/2안이 그대로 공유 (S0~S2, 경량 판정, cascade, 평가, CLI) |
| `plan1_reid/` | **1안**: 상위 판정 = ReID 임베딩 (OSNet / TAO ReIdentificationNet → TensorRT), 1회 수 ms |
| `plan2_vlm/` | **2안 (채택)**: 상위 판정 = 소형 VLM 속성 질의 (Gemma-4-E2B, llama.cpp 서버, 오프라인), 1회 약 15 s |
| `devtools/` | 노트북 ↔ Jetson 개발 브리지 (코드 전송 · 원격 실행 · 결과 회수 · 최종 배포) |
| `datatools/` | **데이터셋 제작** — 녹화(`record`), 자동 라벨(`autolabel`), 규격 검사(`validate`). [촬영 가이드](../datatools/RECORDING_GUIDE.md) |
| `tests/` | 합성 시나리오 테스트 (영상·GPU 불필요) |
| `inputs/` | 교수님 시연 영상 + `labels.csv` (영상은 저장소 제외) |
| `models/` | 모델 파일 (.pt / .onnx / .engine — 저장소 제외) |
| `outputs/<plan>/<tag>/` | 실행 결과 — 예측 CSV, 클립별 JSON, `report.md`, 디버그 영상 |

### theft_core 모듈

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
# 0) 최초 1회: devtools/jetson.yaml 의 user 수정 후 SSH 키 등록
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
python devtools/jetson.py deploy plan1_reid        # → ~/theft_system/theft live --camera 0 --show
```

> 비용(추론 시간) 수치는 **반드시 Jetson 실행 결과**를 쓴다. 노트북 CPU 결과는 로직 확인용이다.

## Jetson 환경 (구성 완료 — 재설치 시 참고)

대여 보드 환경: JetPack 6.2.3 (L4T R36.5), CUDA 12.6, TensorRT 10.3, Python 3.10, **인터넷 없음 · sudo 없음**.
그래서 패키지는 노트북에서 aarch64 wheel을 받아 USB로 옮겨 **사용자 venv** 에만 설치했다 (시스템 파일 변경 없음).

```bash
# [노트북] Jetson용 wheel 받기 (torch는 jetson-ai-lab cu126 빌드)
.venv/Scripts/python -m pip download --dest wheels/jetson --only-binary=:all: --python-version 3.10 \
  --implementation cp --abi cp310 --platform linux_aarch64 --platform manylinux2014_aarch64 \
  --platform manylinux_2_17_aarch64 --platform manylinux_2_28_aarch64 --platform any \
  --index-url https://pypi.jetson-ai-lab.io/jp6/cu126/+simple/ --extra-index-url https://pypi.org/simple \
  torch==2.9.1 torchvision==0.24.1 ultralytics lap onnx onnxslim pyyaml matplotlib
#   + nvidia-cudss-cu12<1 (torch 2.9.1 Jetson 빌드가 libcudss.so.0 을 요구)

# [Jetson] python3-venv 가 없어 --without-pip 로 만들고 pip는 ~/.local 것을 복사
python3 -m venv --without-pip --system-site-packages ~/venvs/theft      # system-site: tensorrt 바인딩 사용
cp -r ~/.local/lib/python3.10/site-packages/pip* ~/venvs/theft/lib/python3.10/site-packages/
export PYTHONNOUSERSITE=1      # ~/.local(다른 실습, numpy 1.x용 빌드)이 venv를 가리지 않게 — devtools가 자동 설정
~/venvs/theft/bin/python -m pip install --no-index --find-links ~/theft_dev/wheels/jetson torch torchvision ultralytics lap onnx onnxslim pyyaml matplotlib
ln -s .../site-packages/nvidia/cu12/lib/libcudss.so.0 .../site-packages/torch/lib/libcudss.so.0

# [Jetson] 모델 엔진 (반드시 Jetson에서 빌드)
#   16:9 입력 전용(384x640): 정사각형 640은 위아래 40%가 여백 계산 → S1 24→18ms, 판정 동일 (9클립 실측)
cp yolo11n.pt yolo11n_384x640.pt
~/venvs/theft/bin/python -c "from ultralytics import YOLO; YOLO('yolo11n_384x640.pt').export(format='engine', imgsz=(384,640), half=True, device=0)"
cd ~/theft_dev && bash plan1_reid/tools/build_engine.sh models/osnet_ain_x1_0_msmt17.onnx
```

### VLM 서버 (2안, 오프라인)

```bash
# [Jetson] llama.cpp — CUDA 빌드 (사용 버전: commit 785322d17, build 12033)
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp && cd ~/llama.cpp && git checkout 785322d17
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j6 --target llama-server

# [노트북] 모델 2개 받기 → USB/scp로 Jetson ~/models/ 에 복사 (Jetson은 인터넷 없음)
#   https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF
#     gemma-4-E2B-it-Q4_K_S.gguf (3.0 GB) · mmproj-F16.gguf (0.99 GB)

# [Jetson] 서버 (./theft run · live · demo 가 자동으로 켠다)
bash plan2_vlm/tools/vlm_server.sh start gemma4     # http://127.0.0.1:8090, 준비 약 30 s
```

| 구성 요소 | 위치 (Jetson) |
|---|---|
| Python venv | `~/venvs/theft` (torch 2.9.1 CUDA, ultralytics 8.4.118, OpenCV 5.1, numpy 2.2) |
| YOLO11n TensorRT FP16 | `~/theft_dev/models/yolo11n_384x640.engine` (기본), `yolo11n.engine` (640x640, 비교용) |
| OSNet-AIN ReID FP16 | `~/theft_dev/models/osnet_ain_x1_0_msmt17_fp16.engine` |
| VLM (2안) | `~/llama.cpp` llama-server + `~/models/gemma-4-E2B-it-Q4_K_S.gguf` + `mmproj-F16.gguf` |

Jetson 시계가 실제보다 약 7일 느리다(인터넷 없음 → 시간 동기화 안 됨). 동작에는 영향 없음.
각 안의 상위 판정 상세는 [plan1_reid/README.md](../plan1_reid/README.md), [plan2_vlm/README.md](../plan2_vlm/README.md).

## 현재 결과 (Jetson 실측, 2안 VLM, 클립 35개 + 교수님 2개)

공지 채점 규칙(p18): THEFT는 시각 ±1초 안일 때만 정답, 놓침이 오경보보다 큰 감점, 보류는 부분 점수.
**점수 가중치는 공지에 숫자가 없어 우리가 정한 값**이다: 정답 1 · 보류 0.5 · 오경보 0 · 놓침 −0.5 · 시각 오차 0 (`theft_core/config.py` `ScoreCfg`).

| 실험군 | 점수 (35개) | 정답 | 보류 | 오경보 | 놓침 | 시각 오차 | 상위 판정 호출 | 클립당 처리 |
|---|---|---|---|---|---|---|---|---|
| B1 경량만 | 16.5 | 22 | 0 | 2 | 11 | 0 | 0 | 11.1 s |
| **P 애매할 때만** | **34.0** | **33** | 2 | **0** | **0** | **0** | **17** | **18.5 s** |
| B3 반출 때 항상 | 34.0 | 33 | 2 | 0 | 0 | 0 | 24 | 21.6 s |

- 도난 18건 모두 ±1초 안 (평균 시각 오차 0.26 s, 최대 0.82 s). 교수님 시연 영상 2개: P 2/2.
- 1안(ReID)으로 같은 35개를 돌리면 P 24.0점(정답 21 · 보류 10 · 놓침 4) → **2안 채택**.
- 보류 2개(c027·c028)는 모두 N1(주인이 다른 방향에서 회수)이다. 같은 사람의 다른 방향 모습과 비슷한 옷의 다른 사람을
  외형만으로 구분할 수 없을 때 오경보(0점) 대신 보류(0.5점)를 내도록 설계했다 (VLM 조합 판정 · t_high 0.52).
- 기준값은 이 35클립의 측정값으로 정했으므로, 처음 보는 영상에서는 점수가 낮아질 수 있다.

| 단계 비용 (Jetson) | |
|---|---|
| S0 변화감지 (밝기 + 색 차이) | 4.4 ms/프레임 |
| S1 YOLO11n TensorRT 384x640 | 18 ms/회 (정사각형 640은 24 ms), 게이트로 전체 프레임의 약 22%만 실행 |
| 2안 상위 판정 (VLM 속성 10문항 × 2명 × crop 묶음 2개) | 약 15 s/회 (묶음 1개면 약 8 s) |
| 40초 클립 전체 | 약 11 s (상위 판정 없음) / 약 26 s (상위 판정 1회) / 평균 18.5 s |
| 실시간 데모 | 약 30–32 fps (VLM은 별도 스레드, 결론은 반출 후 약 13–15 s 뒤 표시) |

라벨: 자동 라벨 + '확인 필요' 클립만 영상 확인으로 보정 (c006 22.5s·T3, c010 25.6s, c011 22.6s, c013 27.5s, c014 28.4s, c015 31.2s·T5,
c018 19.6s, c029 27.4s — 가려진 구간은 그 가운데; N1 c027 26.8s, c028 25.8s; diff c007 sleeve). 상세: 보고서 실패 사례.

보고서(별도 제출): 실험군 비교 · Ablation 7개(공지 p19–20 형식) · 실패 사례 8개. 그래프 재생성: `report/make_charts.py`, `report/ablation_extra.py`.

## 명령 (각 안 공통: `python -m plan1_reid.run ...` / `python -m plan2_vlm.run ...`)

| 명령 | 용도 |
|---|---|
| `offline <clips...> --labels L --policies B1 P B3 [B2] --tag T [--save-video]` | 실험군 비교 + 리포트 (`report.md`) |
| `sweep <clips...> --labels L --param fsm.debounce_sec --values 0.5,1,2,3` | Ablation (표 `sweep.csv` + 그래프 `sweep.png`) |
| `cache-tracks <clips...>` | YOLO 추적 결과 저장 (Jetson) |
| `eval --pred outputs/.../predictions_P.csv --labels L` | 재채점 |
| `bench-heavy -n 30` | 상위 판정 1회 비용 실측 |
| `live --camera 0 --policy P --show --record demo.mp4` | 실시간 데모 (가산점) |

공통 옵션: `--set key=value` (여러 번 가능), `--config path.yaml`.

## 과제 요구사항 대응

| 요구 | 구현 |
|---|---|
| 변화 감지 + 사람 추적 | `change.py` + `gate.py` + `detector.py` |
| 방치·반출 FSM | `fsm.py` — 가림 중 판단 보류(N4), 제자리·근처 복귀 시 반출 취소(N2), 사람 없이 생긴 변화는 물체로 등록하지 않음, 영상 끝 직전 반출도 확정. 반출 시각은 물체 존재 인증(`presence.py`)으로 보정 |
| 경량 1종 + 상위 1종 | 옷 색 히스토그램 + (1안 ReID / 2안 VLM) |
| B1 · P · B3 비교 | 한 번의 실행에서 동시 평가 → S0~S2가 실험군 간 완전히 동일 (`--policies`) |
| Ablation 2개 이상 | 공지 목록 4개(특징 · 애매 구간 폭 · debounce · 게이트) + 추가 3개(S0 색 차이 · 반출 시각 보정 · VLM 조합 판정) — 보고서(별도 제출) |
| 얼굴 인식 금지 | crop의 머리 영역(위 15%)을 경량·상위 판정 모두에서 제외/회색 처리 |
| 물건 위치·종류 하드코딩 금지 | 면적·거리 모두 화면 대비 비율, 물체는 '빈 화면 대비 새로 생겨 머무는 것'으로 탐지 |
| 실시간 데모 (가산점) | `live` — FSM 상태 · 판정 경로(FAST/ESCALATE/보류) · fps 오버레이 녹화 |

## 출력 해석

- `predictions_<policy>.csv`: `clip_id, pred, t_take, path(fast/escalate/light_forced/track/no_event), heavy_calls, yolo_runs, total_ms`
- `clips/<clip>.json`: 이벤트 로그(placed / owner_away / taken / returned), 경량 거리·플래그, 상위 판정 점수·지연
- `report.md`: 실험군 비교표 · 유형별 정확도 · 클립별 결과 (보고서에 그대로 사용)

## AI 도구 사용 (공지 p21)

이 프로젝트의 코드 작성·실험 자동화·문서 작성에 **Anthropic Claude Code(AI 코딩 도우미)** 를 사용했다.
- 사용 범위: 모듈 설계와 구현, Jetson 원격 실행·결과 회수 스크립트, 실험(sweep)·채점 자동화, 실패 사례 분석, 보고서 초안,
  자동 라벨이 '확인 필요'로 표시한 클립의 프레임 확인과 라벨 보정 제안 (팀 검토 대상)
- 팀이 한 일: 과제 방향과 요구사항 결정, 영상 촬영·연출, 촬영 구도·조명, 결과 검토와 채택 결정
- 파라미터의 근거는 각 설정 파일의 주석(`theft_core/config.py`, `plan*/config.yaml`)과 보고서(별도 제출)에
  실측값으로 남겼다 — 발표·질의에서 팀원이 직접 설명할 수 있도록.

