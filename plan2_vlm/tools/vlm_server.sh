#!/bin/bash
# llama.cpp VLM 서버 시작/중지/상태 (Jetson, 오프라인). OpenAI 호환 API: http://127.0.0.1:$PORT/v1/chat/completions
#   bash plan2_vlm/tools/vlm_server.sh start [smolvlm2|gemma4]
#   bash plan2_vlm/tools/vlm_server.sh stop | status
set -uo pipefail
PORT=${VLM_PORT:-8090}
LLAMA=${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}
LOG=${VLM_LOG:-/tmp/theft_vlm_server.log}
PIDFILE=/tmp/theft_vlm_server.pid

model_paths() {
  case "${1:-smolvlm2}" in
    smolvlm2) M=$HOME/vlm_lab/models/smolvlm2/SmolVLM2-2.2B-Instruct-Q4_K_M.gguf
              P=$HOME/vlm_lab/models/smolvlm2/mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf ;;
    gemma4)   M=$HOME/models/gemma-4-E2B-it-Q4_K_S.gguf
              P=$HOME/models/mmproj-F16.gguf ;;
    *) echo "unknown model: $1"; exit 1 ;;
  esac
}

case "${1:-status}" in
  start)
    if curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q ok; then echo "already running on :$PORT"; exit 0; fi
    model_paths "${2:-smolvlm2}"
    for f in "$M" "$P"; do [ -f "$f" ] || { echo "missing: $f"; exit 1; }; done
    nohup "$LLAMA" -m "$M" --mmproj "$P" -ngl 99 -fa on -c 4096 --host 127.0.0.1 --port "$PORT" >"$LOG" 2>&1 &
    echo $! > "$PIDFILE"
    for i in $(seq 1 120); do
      curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q ok && { echo "ready on :$PORT ($(basename "$M"))"; exit 0; }
      sleep 1
    done
    echo "server did not become ready — see $LOG"; tail -20 "$LOG"; exit 1 ;;
  stop)
    [ -f "$PIDFILE" ] && kill "$(cat "$PIDFILE")" 2>/dev/null && rm -f "$PIDFILE" && echo stopped || echo "not running" ;;
  status)
    # 꺼져 있으면 종료 코드 1 → `status || start` 로 자동 시작 가능
    if curl -s -m 2 "http://127.0.0.1:$PORT/health"; then echo; else echo "not running"; exit 1; fi ;;
esac
