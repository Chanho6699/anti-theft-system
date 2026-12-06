"""라이브 화면을 노트북 브라우저로 — `./theft live --web` → http://192.168.55.1:8765

Jetson에 모니터를 붙일 수 없는 시연용. 오버레이를 그린 화면을 MJPEG로 보내고, 판정은 화면 위쪽에 크게(한글) 띄운다.
JPEG 압축은 별도 스레드에서 하므로 감지 루프의 fps에 거의 영향이 없다 (최신 화면만 보내고 밀린 화면은 버림).
"""
from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

from datatools.preview import PORT, FrameHub, serve

STREAM_WIDTH = 960          # 브라우저로 보내는 화면 폭 (원본 1280 → 압축·전송 부담 줄임)

LIVE_PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<title>도난 감지 — 실시간</title>
<style>
 html,body{margin:0;height:100%;background:#111;color:#fff;font-family:"Malgun Gothic",sans-serif;overflow:hidden}
 #bar{height:22vh;display:flex;align-items:center;gap:3vw;padding:0 3vw;box-sizing:border-box;transition:background .2s}
 #label{font-size:13vh;font-weight:800;letter-spacing:.02em;white-space:nowrap}
 #sub{font-size:3.6vh;opacity:.95}
 #meta{margin-left:auto;font-size:2.4vh;opacity:.8;text-align:right;white-space:nowrap}
 #view{height:78vh;display:flex;justify-content:center;align-items:center}
 #view img{max-width:100%;max-height:100%;object-fit:contain}
 .red{background:#D72828}.green{background:#329F3C}.yellow{background:#FFC800;color:#141414}.gray{background:#6E6E6E}
</style></head><body>
<div id="bar" class="gray"><div id="label">연결 중…</div><div id="sub"></div><div id="meta"></div></div>
<div id="view"><img src="/stream" alt="camera"></div>
<script>
const KO={STARTING:"준비 중",NORMAL:"정상",JUDGING:"판정 중…",THEFT:"도난",OWNER:"정상 (주인)",HOLD:"보류"};
async function tick(){
  try{
    const s=await (await fetch('/status',{cache:'no-store'})).json();
    const bar=document.getElementById('bar');
    bar.className=s.color||'gray';
    let lb=KO[s.key]||s.key||'';
    if(s.key==='STARTING'&&s.countdown!=null) lb+=' '+(Math.floor(s.countdown)+1);
    document.getElementById('label').textContent=lb+(s.key?'  '+s.key:'');
    document.getElementById('sub').textContent=s.sub||'';
    document.getElementById('meta').textContent=(s.t!=null?'t '+s.t.toFixed(1)+'s':'')+(s.fps?'  ·  '+s.fps.toFixed(1)+' fps':'');
  }catch(e){document.getElementById('label').textContent='연결 끊김';document.getElementById('bar').className='gray';}
  setTimeout(tick,250);
}
tick();
</script></body></html>"""


class WebView:
    """show(image, status) 를 매 프레임 부르면 최신 화면을 압축해 브라우저로 보낸다."""

    def __init__(self, port: int = PORT, fps: float = 15.0):
        self.hub = FrameHub()
        self.httpd = serve(self.hub, port, page=LIVE_PAGE)
        self._cond = threading.Condition()
        self._img: Optional[np.ndarray] = None
        self._stop = False
        self._period = 1.0 / fps
        threading.Thread(target=self._encode_loop, daemon=True).start()

    def show(self, image: np.ndarray, status: dict) -> None:
        self.hub.set_status(**status)
        with self._cond:
            self._img = image
            self._cond.notify()

    def _encode_loop(self) -> None:
        last = 0.0
        while True:
            wait = last + self._period - time.perf_counter()
            if wait > 0:                      # 기다린 뒤 그 시점의 최신 화면을 가져감
                time.sleep(wait)
            with self._cond:
                self._cond.wait_for(lambda: self._img is not None or self._stop)
                if self._stop:
                    return
                img, self._img = self._img, None
            last = time.perf_counter()
            h, w = img.shape[:2]
            if w > STREAM_WIDTH:
                img = cv2.resize(img, (STREAM_WIDTH, int(h * STREAM_WIDTH / w)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                self.hub.put(buf.tobytes())

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self.httpd.shutdown()
