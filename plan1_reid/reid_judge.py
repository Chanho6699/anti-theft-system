"""1안 상위 판정 — ReID 임베딩 코사인 유사도.

- 입력 crop의 머리 영역은 회색으로 가린다 (얼굴 인식 금지 규칙: 판정 근거를 옷차림으로 제한)
- 주인 갤러리(정면/뒷모습 등 여러 장) vs 반출자 crop들:
      score = mean_t( max_o cos(taker_t, owner_o) )
  → 반출자 각 장이 주인 갤러리 중 '가장 닮은 장면'과 얼마나 닮았는지. N1(다른 방향에서 복귀)에 강함
- score ≥ sim_owner → OWNER,  score ≤ sim_theft → THEFT,  사이 → UNKNOWN
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

import cv2
import numpy as np

from theft_core.config import Config
from theft_core.judge.base import HeavyJudge
from theft_core.tracks import mask_head
from theft_core.types import HeavyResult, PersonCrop, Verdict

from .backends import create_backend


class ReIDJudge(HeavyJudge):
    name = "reid"

    def __init__(self, params: Dict[str, Any], head_ratio: float):
        super().__init__(params, head_ratio)
        p = params
        self.h, self.w = int(p.get("input_h", 256)), int(p.get("input_w", 128))
        self.mean = np.array(p.get("mean", [0.485, 0.456, 0.406]), np.float32).reshape(1, 1, 3)
        self.std = np.array(p.get("std", [0.229, 0.224, 0.225]), np.float32).reshape(1, 1, 3)
        self.scale_255 = bool(p.get("scale_255", True))  # True: [0,1]로 나눈 뒤 mean/std
        self.sim_owner = float(p.get("sim_owner", 0.75))
        self.sim_theft = float(p.get("sim_theft", 0.55))
        self.max_batch = int(p.get("max_batch", 8))
        kw = {"fp16": bool(p.get("fp16", True))} if p.get("backend") == "onnxruntime" else {}
        self.backend = create_backend(p.get("backend", "tensorrt"), p["model"], **kw)

    # ------------------------------------------------------------------
    def _preprocess(self, crops: List[PersonCrop]) -> np.ndarray:
        imgs = []
        for c in crops:
            img = mask_head(c, self.head_ratio)
            img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
            if self.scale_255:
                img /= 255.0
            img = (img - self.mean) / self.std
            imgs.append(img.transpose(2, 0, 1))
        return np.stack(imgs, axis=0)

    def embed(self, crops: List[PersonCrop]) -> np.ndarray:
        x = self._preprocess(crops)
        feats = [self.backend(x[i:i + self.max_batch]) for i in range(0, len(x), self.max_batch)]
        f = np.concatenate(feats, axis=0).astype(np.float32)
        return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)

    def compare(self, owner: List[PersonCrop], taker: List[PersonCrop]) -> HeavyResult:
        t0 = time.perf_counter()
        emb = self.embed(owner + taker)  # 한 배치로 처리 → 호출 1회
        eo, et = emb[:len(owner)], emb[len(owner):]
        sim = et @ eo.T                                   # (taker, owner)
        score = float(sim.max(axis=1).mean())
        if score >= self.sim_owner:
            v = Verdict.OWNER
        elif score <= self.sim_theft:
            v = Verdict.THEFT
        else:
            v = Verdict.UNKNOWN
        ms = (time.perf_counter() - t0) * 1e3
        return HeavyResult(v, score, ms, {"n_owner": len(owner), "n_taker": len(taker),
                                          "sim_min": round(float(sim.min()), 4), "sim_max": round(float(sim.max()), 4)})

    def observe(self, crops: List[PersonCrop]) -> int:
        self.embed(crops)
        return len(crops)

    def warmup(self) -> None:
        dummy = PersonCrop(0, 0.0, 0, np.zeros((256, 128, 3), np.uint8), None, (0, 0, 1, 1), False, False, False, 1.0)
        for _ in range(3):
            self.embed([dummy] * 4)


def build_heavy(cfg: Config) -> HeavyJudge:
    return ReIDJudge(cfg.heavy, cfg.crop.head_ratio)
