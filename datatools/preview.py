"""촬영 화면 실시간 미리보기 — Jetson 웹캠 영상을 노트북 브라우저로 본다 (http://192.168.55.1:8765).

카메라는 한 프로세스만 열 수 있으므로 ffmpeg 하나가 녹화 파일과 미리보기를 동시에 출력한다:
    ffmpeg -i /dev/video0  -c:v copy clip.mkv            (녹화: 재인코딩 없음 → 30fps 유지)
                           -c:v copy -f mjpeg pipe:1     (미리보기: 카메라 JPEG를 그대로 전달)
녹화하지 않는 동안에는 미리보기 출력만 있는 ffmpeg를 돌린다. 영상은 Jetson↔노트북 USB 링크로만 전송된다.

    python -m datatools.record --out clips --preview     # 구도 맞추기 (미리보기만)
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, List, Optional

PORT = 8765
STREAM_FPS = 15            # 브라우저로 보내는 fps (녹화는 30fps 그대로)


class FrameHub:
    """가장 최근 JPEG 1장 + 화면에 표시할 상태."""

    def __init__(self):
        self._cond = threading.Condition()
        self.jpeg: Optional[bytes] = None
        self.seq = 0
        self.status: Dict = {"state": "idle"}

    def put(self, jpeg: bytes) -> None:
        with self._cond:
            self.jpeg, self.seq = jpeg, self.seq + 1
            self._cond.notify_all()

    def wait(self, last_seq: int, timeout: float = 2.0):
        with self._cond:
            self._cond.wait_for(lambda: self.seq != last_seq, timeout)
            return self.seq, self.jpeg

    def set_status(self, **kw) -> None:
        self.status = dict(kw)


class CameraFeed:
    """ffmpeg 1개로 카메라를 연다. record_to가 있으면 그 파일로 녹화(-c:v copy), hub가 있으면 미리보기 출력."""

    def __init__(self, ff: str, device: str, size: str, fps: int, hub: Optional[FrameHub] = None,
                 record_to: Optional[Path] = None, seconds: Optional[float] = None):
        cmd: List[str] = [ff, "-y", "-loglevel", "error", "-f", "v4l2", "-input_format", "mjpeg",
                          "-video_size", size, "-framerate", str(fps), "-i", device]
        dur = ["-t", f"{seconds:.2f}"] if seconds else []
        if record_to is not None:
            cmd += dur + ["-map", "0:v", "-c:v", "copy", str(record_to)]
        if hub is not None:
            # 웹캠 MJPEG에는 허프만 표를 생략한 프레임이 있다 → mjpeg2jpeg로 표준 JPEG로 만들어 브라우저 호환
            cmd += dur + ["-map", "0:v", "-c:v", "copy", "-bsf:v", "mjpeg2jpeg", "-f", "mjpeg", "pipe:1"]
        self.hub = hub
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE if hub else subprocess.DEVNULL,
                                     stdin=subprocess.DEVNULL)
        if hub is not None:
            threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        """stdout의 연속 JPEG를 SOI(FFD8)~EOI(FFD9)로 잘라 hub에 넣는다 (계속 읽어야 ffmpeg가 막히지 않음)."""
        buf = b""
        out = self.proc.stdout
        while True:
            chunk = out.read1(1 << 16) if hasattr(out, "read1") else out.read(1 << 16)
            if not chunk:
                return
            buf += chunk
            while True:
                s = buf.find(b"\xff\xd8")
                if s < 0:
                    buf = b""
                    break
                e = buf.find(b"\xff\xd9", s + 2)
                if e < 0:
                    buf = buf[s:]
                    break
                self.hub.put(buf[s:e + 2])
                buf = buf[e + 2:]

    def wait(self) -> int:
        return self.proc.wait()

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


class IdlePreview:
    """녹화하지 않는 동안의 미리보기. 시작 직후 카메라 제어값을 넣는다 (스트리밍 중에만 적용되는 웹캠)."""

    def __init__(self, ff: str, device: str, size: str, fps: int, hub: FrameHub, apply: Callable[[], None]):
        self.args = (ff, device, size, fps, hub)
        self.apply = apply
        self.feed: Optional[CameraFeed] = None

    def start(self) -> None:
        if self.feed is None:
            self.feed = CameraFeed(*self.args)
            for delay in (0.3, 0.7):
                time.sleep(delay)
                self.apply()

    def stop(self) -> None:
        if self.feed is not None:
            self.feed.stop()
            self.feed = None


# ---------------------------------------------------------------------- http
_PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>촬영 미리보기</title>
<style>
 body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif}
 #bar{display:flex;gap:16px;align-items:center;padding:8px 14px;font-size:18px}
 #st{font-weight:700} .rec{color:#ff4d4d} .idle{color:#8fd18f} .busy{color:#f0c060}
 #wrap{position:relative;max-width:1280px;margin:0 auto}
 #wrap img{width:100%;display:block;background:#000}
 #grid{position:absolute;inset:0;pointer-events:none;display:none;
  background-image:linear-gradient(to right,transparent 33.2%,rgba(255,255,255,.35) 33.3%,transparent 33.4%,
  transparent 66.5%,rgba(255,255,255,.35) 66.6%,transparent 66.7%),
  linear-gradient(to bottom,transparent 33.2%,rgba(255,255,255,.35) 33.3%,transparent 33.4%,
  transparent 66.5%,rgba(255,255,255,.35) 66.6%,transparent 66.7%)}
 #bar label{font-size:14px;color:#aaa;margin-left:auto}
</style></head><body>
<div id="bar"><span id="st" class="idle">연결 중…</span><span id="clip"></span>
<label><input type="checkbox" id="g"> 3분할 격자</label></div>
<div id="wrap"><img src="/stream" alt="camera"><div id="grid"></div></div>
<script>
const st=document.getElementById('st'),clip=document.getElementById('clip');
document.getElementById('g').onchange=e=>document.getElementById('grid').style.display=e.target.checked?'block':'none';
async function poll(){
 try{const s=await (await fetch('/status',{cache:'no-store'})).json();
  if(s.state==='rec'){st.className='rec';
   st.textContent=s.elapsed<0?'● 녹화 준비':`● 녹화 중 ${s.elapsed.toFixed(0)}s / ${s.sec}s`;}
  else if(s.state==='convert'){st.className='busy';st.textContent='변환·검사 중';}
  else {st.className='idle';st.textContent='대기 (녹화 아님)';}
  clip.textContent=s.clip||'';
 }catch(e){st.className='busy';st.textContent='연결 끊김';}
 setTimeout(poll,500);}
poll();
</script></body></html>"""


def serve(hub: FrameHub, port: int = PORT, page: Optional[str] = None) -> ThreadingHTTPServer:
    html = (page or _PAGE).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # 접속 로그로 터미널을 어지럽히지 않음
            pass

        def do_GET(self):
            if self.path.startswith("/stream"):
                return self._stream()
            if self.path.startswith("/status"):
                s = dict(hub.status)
                if s.get("state") == "rec":
                    s["elapsed"] = round(time.time() - s.get("t0", time.time()), 1)
                return self._send(json.dumps(s).encode(), "application/json")
            return self._send(html, "text/html; charset=utf-8")

        def _send(self, body: bytes, ctype: str):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq, last_sent = -1, 0.0
            try:
                while True:
                    seq, jpg = hub.wait(seq)
                    if jpg is None or time.time() - last_sent < 1.0 / STREAM_FPS:
                        continue
                    last_sent = time.time()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
