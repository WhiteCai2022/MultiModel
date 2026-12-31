"""Fetch the two pinned snapshots without needing a Hugging Face account."""

import hashlib
import os
import sys
import tempfile
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry


MODELS = {
    "paper": (
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
        ["sentencepiece.bpe.model"],
    ),
    "image": (
        "google/siglip2-base-patch16-224",
        "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
        "612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b",
        ["preprocessor_config.json", "tokenizer.model"],
    ),
}


def prepare(kind: str) -> Path:
    repo, revision, checksum, extras = MODELS[kind]
    base = Path(__file__).resolve().parents[1] / "models"
    dest = Path(os.getenv("MM_MODELS", base)) / repo.split("/")[-1]
    dest.mkdir(exist_ok=True, parents=True)
    host = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    files = ["config.json", "tokenizer_config.json", "special_tokens_map.json",
             "tokenizer.json", *extras, "model.safetensors"]
    with requests.Session() as client:
        retries = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        client.mount("https://", HTTPAdapter(max_retries=retries))
        for name in files:
            target = dest / name
            if target.is_file() and target.stat().st_size:
                continue
            if os.getenv("HF_HUB_OFFLINE") == "1":
                raise RuntimeError(f"离线模式下缺少 {target}，请先联网下载模型。")
            print(f"下载 {repo}/{name} …", file=sys.stderr, flush=True)
            url = f"{host}/{repo}/resolve/{revision}/{name}"
            with tempfile.NamedTemporaryFile(dir=dest, suffix=".part", delete=False) as f:
                temp = Path(f.name)
            try:
                digest = hashlib.sha256()
                with client.get(url, stream=True, timeout=(15, 100)) as response:
                    response.raise_for_status()
                    with temp.open("wb") as f:
                        for chunk in response.iter_content(1024 * 1024):
                            f.write(chunk)
                            digest.update(chunk)
                if name == "model.safetensors" and digest.hexdigest() != checksum:
                    raise RuntimeError(f"{repo} 权重校验失败，请检查下载源后重试。")
                temp.replace(target)
            except requests.RequestException as exc:
                raise RuntimeError(f"无法下载 {repo}/{name}，请检查网络或设置 HF_ENDPOINT。") from exc
            finally:
                temp.unlink(missing_ok=True)
    return dest


if __name__ == "__main__":
    for key in sys.argv[1:] or MODELS:
        print(prepare(key))
