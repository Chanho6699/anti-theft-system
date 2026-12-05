# 2안 — 경량(옷 색) + 상위 판정(소형 VLM)

Jetson의 **llama.cpp `llama-server`**(OpenAI 호환, 오프라인)로 **Gemma-4-E2B-it (Q4_K_S + mmproj F16)** 을 띄워 사용한다.
머리 영역은 회색으로 가리고, 프롬프트에서도 옷차림만 보라고 지시한다 (얼굴 사용 금지).

## 판정 방식 (`heavy.answer_mode`)

| 모드 | 방법 | 교수님 영상 2개 결과 |
|---|---|---|
| **attributes (기본)** | 주인/반출자 콜라주 **각각**에 옷 속성 yes/no 질문 7개(로고·줄무늬·후드·지퍼재킷·니트·반팔·가방) → 첫 토큰 확률로 P(yes) → 속성 벡터를 **코드에서 비교**. 최대 차이 ≥ `d_theft` → THEFT, ≤ `d_owner` → OWNER | **2/2** (도난 0.94 / 주인 0.001) |
| logprob | 두 콜라주를 함께 주고 "같은 옷인가?" yes/no 확률 | 0/2 — 두 이미지 '비교'는 소형 VLM이 불안정 |
| json | 같은 질문을 JSON 자기보고 확신도로 (Ollama 등 logprob 미지원 서버용) | SmolVLM2: 확신도 0.0, 모순된 답 |

**설계 근거 (실측)**: 소형 VLM은 두 이미지 비교 질문에 답이 뒤집히거나 한쪽으로 쏠렸지만, 한 사람의 속성 인식은 안정적이었다.
그래서 VLM에게는 '인식'만 맡기고 '비교'는 코드로 한다. 어떤 속성이 달랐는지(`differences`)가 그대로 판정 근거가 된다.
같은 이미지에 질문만 바꾸므로 llama.cpp의 prompt cache가 이미지 인코딩을 재사용한다 (질문당 약 0.37 s).

## 서버
```bash
bash plan2_vlm/tools/vlm_server.sh start gemma4     # 또는 smolvlm2 (SmolVLM2-2.2B, 약함)
bash plan2_vlm/tools/vlm_server.sh status | stop
```
Gemma-4는 기본적으로 thinking 토큰(`<|channel>`)부터 출력하므로 `extra_body.chat_template_kwargs.enable_thinking: false` 가 필수다 (config.yaml에 설정됨).
메모리: Gemma-4 서버 + YOLO/ReID 엔진 동시 상주 시 여유 약 2 GB.

## 실행
```powershell
python devtools/jetson.py run plan2_vlm bench-heavy -n 5
python devtools/jetson.py run plan2_vlm offline inputs --labels inputs/labels.csv --tag vlm1
python devtools/jetson.py run plan2_vlm --set heavy.debug_dir=outputs/plan2_vlm/vlm_debug offline inputs   # VLM 입력 이미지 저장
```

## 조절 항목 (`config.yaml` → `heavy`)
| 키 | 의미 | 실측 |
|---|---|---|
| `tile_h` | 콜라주 타일 높이 | 224: 2/2 · 320: 2/2 · 448: 1/2 (로고는 잡지만 니트 오판) → 224 |
| `max_crops` | 사람당 crop 수 (콜라주 장수) | 3 |
| `d_theft` / `d_owner` | 속성 차이 임계값 (사이 = UNKNOWN) | 0.5 / 0.2 — dev 클립으로 재보정 필요 |
| `attributes` | 질문 목록 덮어쓰기 | 모자(T4)는 머리 마스킹 때문에 현재 판별 불가 |
