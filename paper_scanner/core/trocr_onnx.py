"""100% Offline TrOCR Handwriting Recognition using pure ONNX Runtime + tokenizers (no PyTorch)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

from paper_scanner.paths import get_models_dir


class TrOCROnnxEngine:
    """Runs quantized TrOCR encoder + merged KV-cache decoder purely via ONNX Runtime on CPU."""

    def __init__(self, model_dir: Optional[str | Path] = None) -> None:
        self.model_dir = Path(model_dir) if model_dir else (get_models_dir() / "trocr-small-handwritten")
        self._enc: Optional[ort.InferenceSession] = None
        self._dec: Optional[ort.InferenceSession] = None
        self._tokenizer: Optional[Tokenizer] = None
        self._img_size = (384, 384)
        self._mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self._std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self._decoder_start_id = 2
        self._eos_id = 2
        self._pad_id = 1
        self._num_layers = 6
        self._num_heads = 8
        self._head_dim = 32
        self._dec_input_names: list[str] = []
        self._dec_output_names: list[str] = []
        self._loaded = False

    def is_available(self) -> bool:
        enc_p = self.model_dir / "onnx" / "encoder_model_quantized.onnx"
        dec_p = self.model_dir / "onnx" / "decoder_model_merged_quantized.onnx"
        tok_p = self.model_dir / "tokenizer.json"
        return enc_p.exists() and dec_p.exists() and tok_p.exists()

    def load(self) -> None:
        if self._loaded:
            return
        if not self.is_available():
            raise FileNotFoundError(f"Offline TrOCR ONNX model files not found in: {self.model_dir}")

        pre_p = self.model_dir / "preprocessor_config.json"
        if pre_p.exists():
            pre = json.loads(pre_p.read_text(encoding="utf-8"))
            sz = pre.get("size", {"height": 384, "width": 384})
            self._img_size = (int(sz.get("width", 384)), int(sz.get("height", 384)))
            self._mean = np.array(pre.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
            self._std = np.array(pre.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32)

        gen_p = self.model_dir / "generation_config.json"
        if gen_p.exists():
            gen = json.loads(gen_p.read_text(encoding="utf-8"))
            self._decoder_start_id = int(gen.get("decoder_start_token_id", 2))
            self._eos_id = int(gen.get("eos_token_id", 2))
            self._pad_id = int(gen.get("pad_token_id", 1))

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4

        enc_p = self.model_dir / "onnx" / "encoder_model_quantized.onnx"
        dec_p = self.model_dir / "onnx" / "decoder_model_merged_quantized.onnx"
        self._enc = ort.InferenceSession(str(enc_p), sess_options=opts, providers=["CPUExecutionProvider"])
        self._dec = ort.InferenceSession(str(dec_p), sess_options=opts, providers=["CPUExecutionProvider"])
        self._tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))

        self._dec_input_names = [i.name for i in self._dec.get_inputs()]
        self._dec_output_names = [o.name for o in self._dec.get_outputs()]
        # Detect layer count and head dim dynamically from ONNX graph
        dec_layers = [
            int(name.split(".")[1])
            for name in self._dec_input_names
            if name.startswith("past_key_values.") and name.endswith(".decoder.key")
        ]
        if dec_layers:
            self._num_layers = max(dec_layers) + 1
        for inp in self._dec.get_inputs():
            if inp.name == "past_key_values.0.decoder.key" and len(inp.shape) == 4:
                if isinstance(inp.shape[1], int):
                    self._num_heads = inp.shape[1]
                if isinstance(inp.shape[3], int):
                    self._head_dim = inp.shape[3]
        self._loaded = True

    def _preprocess(self, bgr_crop: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB) if bgr_crop.ndim == 3 else cv2.cvtColor(bgr_crop, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(rgb).resize(self._img_size, Image.Resampling.BICUBIC)
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        arr = (arr - self._mean) / self._std
        arr = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)
        return np.ascontiguousarray(arr, dtype=np.float32)

    @staticmethod
    def _softmax_max(logits_1d: np.ndarray) -> tuple[int, float]:
        token_id = int(np.argmax(logits_1d))
        max_v = float(logits_1d[token_id])
        shifted = logits_1d - max_v
        probs = np.exp(shifted)
        conf = float(probs[token_id] / np.sum(probs))
        return token_id, conf

    def recognize_line(self, bgr_crop: np.ndarray, max_new_tokens: int = 48) -> tuple[str, float]:
        """Recognize a single line crop of handwritten (or printed) text and return (text, confidence)."""
        if bgr_crop is None or bgr_crop.size == 0:
            return "", 0.0
        self.load()
        assert self._enc is not None and self._dec is not None and self._tokenizer is not None

        pixel_values = self._preprocess(bgr_crop)
        enc_hidden = self._enc.run(None, {"pixel_values": pixel_values})[0]

        generated = [self._decoder_start_id]
        token_confs: list[float] = []

        # Initial empty KV cache for step 0
        past_kv: dict[str, np.ndarray] = {}
        empty_kv = np.zeros((1, self._num_heads, 0, self._head_dim), dtype=np.float32)
        for i in range(self._num_layers):
            past_kv[f"past_key_values.{i}.decoder.key"] = empty_kv
            past_kv[f"past_key_values.{i}.decoder.value"] = empty_kv
            past_kv[f"past_key_values.{i}.encoder.key"] = empty_kv
            past_kv[f"past_key_values.{i}.encoder.value"] = empty_kv

        for step in range(max_new_tokens):
            use_cache = step > 0
            cur_ids = np.array([[generated[-1]]], dtype=np.int64)
            feeds: dict[str, np.ndarray] = {
                "input_ids": cur_ids,
                "encoder_hidden_states": enc_hidden,
            }
            feeds.update(past_kv)
            if "use_cache_branch" in self._dec_input_names:
                feeds["use_cache_branch"] = np.array([use_cache], dtype=np.bool_)

            outputs = self._dec.run(None, feeds)
            out_map = dict(zip(self._dec_output_names, outputs))
            logits = out_map["logits"][0, -1, :]
            next_id, prob = self._softmax_max(logits)

            if next_id == self._eos_id:
                break
            generated.append(next_id)
            token_confs.append(prob)

            # Update KV cache (decoder KV always updates; encoder KV stays from step 0)
            for i in range(self._num_layers):
                past_kv[f"past_key_values.{i}.decoder.key"] = out_map[f"present.{i}.decoder.key"]
                past_kv[f"past_key_values.{i}.decoder.value"] = out_map[f"present.{i}.decoder.value"]
                if not use_cache:
                    past_kv[f"past_key_values.{i}.encoder.key"] = out_map[f"present.{i}.encoder.key"]
                    past_kv[f"past_key_values.{i}.encoder.value"] = out_map[f"present.{i}.encoder.value"]

        text = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
        if not token_confs:
            return text, 0.0
        # Geometric mean of token probabilities gives well-calibrated sequence confidence
        mean_log = sum(math.log(max(c, 1e-6)) for c in token_confs) / len(token_confs)
        conf = float(math.exp(mean_log))
        return text, float(np.clip(conf, 0.0, 1.0))
