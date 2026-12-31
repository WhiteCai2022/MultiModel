"""Two independent encoders. Only load the selected model on first use."""

import os
from functools import cached_property

import numpy as np
from PIL import Image

from .weights import prepare


class Encoders:
    def __init__(self, device: str = "auto"):
        self.device = device

    @cached_property
    def torch(self):
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        import torch

        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("当前环境无法使用 CUDA，请改用 --device cpu 或 --device auto。")
        if self.device == "cpu":
            torch.set_num_threads(min(8, torch.get_num_threads()))
        return torch

    def _load(self, kind):
        torch = self.torch
        from transformers import AutoModel, AutoTokenizer, __version__

        if kind == "image" and tuple(int(x) for x in __version__.split(".")[:2]) < (4, 49):
            raise RuntimeError("当前 Transformers 太旧，请激活项目虚拟环境并安装 requirements.txt。")
        path = prepare(kind)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True)
        if self.device == "cuda":
            model.to(dtype=torch.float16)
        return tokenizer, model.eval().to(self.device)

    @cached_property
    def e5(self):
        return self._load("paper")

    @cached_property
    def siglip(self):
        tokenizer, model = self._load("image")
        from transformers import SiglipImageProcessor

        processor = SiglipImageProcessor.from_pretrained(prepare("image"), local_files_only=True)
        return tokenizer, model, processor

    def _normalize(self, tensor):
        return self.torch.nn.functional.normalize(tensor.float(), dim=-1).cpu().numpy()

    def texts(self, texts: list[str], *, query: bool) -> np.ndarray:
        tokenizer, model = self.e5
        prefix = "query: " if query else "passage: "
        batches = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), 16):
                tokens = tokenizer([prefix + t for t in texts[start:start + 16]],
                                   padding=True, truncation=True, max_length=512,
                                   return_tensors="pt").to(self.device)
                mask = tokens.attention_mask[..., None]
                hidden = model(**tokens).last_hidden_state.float()
                # Padding must not affect the mean or the retrieval score.
                batches.append(self._normalize((hidden * mask).sum(1) / mask.sum(1)))
        return np.concatenate(batches)

    def images(self, images: list[Image.Image]) -> np.ndarray:
        _, model, processor = self.siglip
        pixels = processor(images=images, return_tensors="pt").pixel_values
        with self.torch.inference_mode():
            return self._normalize(model.get_image_features(
                pixel_values=pixels.to(device=self.device, dtype=model.dtype)))

    def image_query(self, query: str) -> np.ndarray:
        tokenizer, model, _ = self.siglip
        tokens = tokenizer([query.lower()], padding="max_length", max_length=64,
                           truncation=True, return_tensors="pt")
        with self.torch.inference_mode():
            return self._normalize(model.get_text_features(
                input_ids=tokens.input_ids.to(self.device)))[0]
