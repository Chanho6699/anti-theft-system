"""로컬 VLM 서버 클라이언트 (표준 라이브러리만 사용).

  ollama : Ollama 네이티브 API  POST {url}/api/chat   (Jetson: jetson-containers 또는 공식 설치 스크립트)
  openai : OpenAI 호환 API      POST {url}/v1/chat/completions  (llama.cpp server, vLLM 등)
"""
from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


def encode_jpeg_b64(img_bgr: np.ndarray, quality: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


@dataclass
class VLMReply:
    text: str
    prompt_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    first_token_probs: Optional[Dict[str, float]] = None  # 첫 출력 토큰 후보 → 확률 (logprobs 요청 시)


class VLMClient:
    def __init__(self, api: str, url: str, model: str, timeout: float = 60.0, temperature: float = 0.0,
                 max_tokens: int = 160, keep_alive: str = "30m", json_mode: bool = True,
                 extra_body: Optional[Dict[str, Any]] = None):
        if api not in ("ollama", "openai"):
            raise ValueError(f"unknown VLM api: {api}")
        self.api, self.url, self.model = api, url.rstrip("/"), model
        self.timeout, self.temperature, self.max_tokens = timeout, temperature, max_tokens
        self.keep_alive, self.json_mode = keep_alive, json_mode
        self.extra_body = dict(extra_body or {})  # 서버별 추가 옵션 (예: chat_template_kwargs)

    def chat(self, system: str, user: str, images: List[np.ndarray], json_mode: Optional[bool] = None,
             max_tokens: Optional[int] = None, top_logprobs: int = 0, images_first: bool = False) -> VLMReply:
        """top_logprobs > 0: 첫 출력 토큰의 후보 확률을 함께 받는다 (OpenAI 호환 서버만)."""
        b64 = [encode_jpeg_b64(im) for im in images]
        json_mode = self.json_mode if json_mode is None else json_mode
        max_tokens = self.max_tokens if max_tokens is None else max_tokens
        if self.api == "ollama":
            body: Dict[str, Any] = {
                "model": self.model, "stream": False, "keep_alive": self.keep_alive,
                "options": {"temperature": self.temperature, "num_predict": max_tokens},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user, "images": b64}],
            }
            if json_mode:
                body["format"] = "json"
            data = self._post("/api/chat", body)
            return VLMReply(data["message"]["content"], data.get("prompt_eval_count"), data.get("eval_count"))

        imgs = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in b64]
        text = [{"type": "text", "text": user}]
        # 이미지를 앞에 두면 같은 이미지에 질문만 바꿀 때 서버의 prompt cache(이미지 인코딩)를 재사용
        content: List[Dict[str, Any]] = imgs + text if images_first else text + imgs
        body = {"model": self.model, "temperature": self.temperature, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        body.update(self.extra_body)
        if top_logprobs > 0:
            body["logprobs"] = True
            body["top_logprobs"] = top_logprobs
        data = self._post("/v1/chat/completions", body)
        usage = data.get("usage", {})
        choice = data["choices"][0]
        probs = None
        lp = (choice.get("logprobs") or {}).get("content") or []
        if lp:
            probs = {}
            for cand in lp[0].get("top_logprobs", []):
                probs[cand["token"]] = probs.get(cand["token"], 0.0) + float(np.exp(cand["logprob"]))
        return VLMReply(choice["message"]["content"], usage.get("prompt_tokens"), usage.get("completion_tokens"), probs)

    def p_yes(self, system: str, question: str, image: np.ndarray) -> Optional[float]:
        """한 이미지에 대한 yes/no 질문 → P(yes) (첫 토큰 확률). yes/no 토큰이 없으면 None."""
        r = self.chat(system, question + " Answer yes or no.", [image], json_mode=False, max_tokens=1,
                      top_logprobs=10, images_first=True)
        probs = r.first_token_probs or {}
        py = sum(v for k, v in probs.items() if k.strip().lower().startswith("yes"))
        pn = sum(v for k, v in probs.items() if k.strip().lower().startswith("no"))
        return None if py + pn < 0.2 else py / (py + pn)

    def _post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise ConnectionError(f"VLM server not reachable at {self.url}{path}: {e}") from e
