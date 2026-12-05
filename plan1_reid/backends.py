"""ReID 임베딩 추론 백엔드 — 같은 ONNX 모델을 환경에 맞게 실행.

  tensorrt    : Jetson 권장. trtexec로 만든 .engine (FP16). 버퍼는 torch CUDA 텐서 사용
  onnxruntime : onnxruntime(-gpu). TensorRT → CUDA → CPU 순으로 provider 선택
  opencv      : cv2.dnn (CPU). 노트북에서 로직 확인용 — 비용 수치로 쓰지 말 것
입력: float32 NCHW (전처리는 reid_judge 담당), 출력: (N, D) 임베딩
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class EmbeddingBackend(ABC):
    @abstractmethod
    def __call__(self, batch: np.ndarray) -> np.ndarray:
        ...


class OnnxRuntimeBackend(EmbeddingBackend):
    def __init__(self, path: str, fp16: bool = True, cache_dir: str = "cache/ort_trt"):
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = []
        if "TensorrtExecutionProvider" in avail:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            providers.append(("TensorrtExecutionProvider", {
                "trt_fp16_enable": fp16, "trt_engine_cache_enable": True, "trt_engine_cache_path": cache_dir}))
        if "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        self.sess = ort.InferenceSession(path, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.providers = self.sess.get_providers()

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.input_name: batch.astype(np.float32)})[0]


class OpenCVBackend(EmbeddingBackend):
    def __init__(self, path: str):
        import cv2

        self.net = cv2.dnn.readNetFromONNX(path)

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        outs = []
        for i in range(batch.shape[0]):  # 정적 배치로 export된 모델도 동작하도록 1장씩
            self.net.setInput(batch[i:i + 1].astype(np.float32))
            outs.append(self.net.forward().reshape(1, -1))
        return np.concatenate(outs, axis=0)


class TensorRTBackend(EmbeddingBackend):
    """TensorRT 8.6+/10.x name-based I/O API. 동적 배치 엔진 지원."""

    def __init__(self, path: str):
        import tensorrt as trt
        import torch

        self.torch = torch
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"failed to load TensorRT engine: {path}")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.stream = torch.cuda.Stream()

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).cuda()
        self.ctx.set_input_shape(self.inp, tuple(x.shape))
        out_shape = tuple(self.ctx.get_tensor_shape(self.out))
        y = torch.empty(out_shape, dtype=torch.float32, device="cuda")
        self.ctx.set_tensor_address(self.inp, int(x.data_ptr()))
        self.ctx.set_tensor_address(self.out, int(y.data_ptr()))
        with torch.cuda.stream(self.stream):
            self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return y.cpu().numpy().reshape(batch.shape[0], -1)


def create_backend(kind: str, path: str, **kw) -> EmbeddingBackend:
    if not Path(path).exists():
        raise FileNotFoundError(f"ReID model not found: {path}  (plan1_reid/README.md의 모델 준비 참고)")
    if kind == "tensorrt":
        return TensorRTBackend(path)
    if kind == "onnxruntime":
        return OnnxRuntimeBackend(path, **kw)
    if kind == "opencv":
        return OpenCVBackend(path)
    raise ValueError(f"unknown ReID backend: {kind}")
