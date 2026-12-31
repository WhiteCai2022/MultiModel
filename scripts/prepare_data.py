"""下载 Experiment 2 附录的公开样本。默认取 8 篇代表性论文和 COCO128 的全部图片。"""

import argparse
import hashlib
import re
import shutil
import sys
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

COCO_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
COCO_SHA256 = "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e"
# 前 8 篇覆盖语言、视觉、强化学习、多模态与生成。文件名略去 Windows 不支持的符号。
PAPERS = [
    ("1706.03762", "Attention Is All You Need"),
    ("1512.03385", "Deep Residual Learning for Image Recognition"),
    ("1312.5602", "Playing Atari with Deep Reinforcement Learning"),
    ("1810.04805", "BERT Pre-training of Deep Bidirectional Transformers for Language Understanding"),
    ("1506.02640", "You Only Look Once Unified, Real-Time Object Detection"),
    ("1707.06347", "Proximal Policy Optimization Algorithms"),
    ("2103.00020", "Learning Transferable Visual Models From Natural Language Supervision"),
    ("2006.11239", "Denoising Diffusion Probabilistic Models"),
    ("2010.11929", "An Image is Worth 16x16 Words Transformers for Image Recognition at Scale"),
    ("2005.12872", "End-to-End Object Detection with Transformers"),
    ("1703.06870", "Mask R-CNN"),
    ("2111.06377", "Masked Autoencoders Are Scalable Vision Learners"),
    ("2304.07193", "DINOv2 Learning Robust Visual Features without Supervision"),
    ("2508.10104", "DINOv3"),
    ("2304.02643", "Segment Anything"),
    ("2511.16719", "SAM 3 Segment Anything with Concepts"),
    ("2005.14165", "Language Models are Few-Shot Learners"),
    ("1908.10084", "Sentence-BERT Sentence Embeddings using Siamese BERT-Networks"),
    ("2004.04906", "Dense Passage Retrieval for Open-Domain Question Answering"),
    ("2005.11401", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"),
    ("2407.21783", "The Llama 3 Herd of Models"),
    ("2501.12948", "DeepSeek-R1 Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"),
    ("2505.09388", "Qwen3 Technical Report"),
    ("2606.19348", "DeepSeek-V4 Towards Highly Efficient Million-Token Context Intelligence"),
    ("2201.12086", "BLIP Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation"),
    ("2301.12597", "BLIP-2 Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models"),
    ("2204.14198", "Flamingo a Visual Language Model for Few-Shot Learning"),
    ("2304.08485", "Visual Instruction Tuning"),
    ("2303.15343", "Sigmoid Loss for Language Image Pre-Training"),
    ("2311.06242", "Florence-2 Advancing a Unified Representation for a Variety of Vision Tasks"),
    ("2303.08774", "GPT-4 Technical Report"),
    ("2502.14786", "SigLIP 2 Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features"),
    ("2511.21631", "Qwen3-VL Technical Report"),
    ("1312.6114", "Auto-Encoding Variational Bayes"),
    ("1406.2661", "Generative Adversarial Networks"),
    ("2010.02502", "Denoising Diffusion Implicit Models"),
    ("2112.10752", "High-Resolution Image Synthesis with Latent Diffusion Models"),
    ("2212.09748", "Scalable Diffusion Models with Transformers"),
    ("2210.02747", "Flow Matching for Generative Modeling"),
    ("2209.03003", "Flow Straight and Fast Learning to Generate and Transfer Data with Rectified Flow"),
    ("2503.20314", "Wan Open and Advanced Large-Scale Video Generative Models"),
    ("2607.19064", "Mage-Flow An Efficient Native-Resolution Foundation Model for Image Generation and Editing"),
    ("1801.01290", "Soft Actor-Critic Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor"),
    ("1803.10122", "World Models"),
    ("2307.15818", "RT-2 Vision-Language-Action Models Transfer Web Knowledge to Robotic Control"),
    ("2406.09246", "OpenVLA An Open-Source Vision-Language-Action Model"),
    ("2410.24164", "pi0 A Vision-Language-Action Flow Model for General Robot Control"),
    ("2506.09985", "V-JEPA 2 Self-Supervised Video Models Enable Understanding, Prediction and Planning"),
    ("2603.14482", "V-JEPA 2.1 Unlocking Dense Features in Video Self-Supervised Learning"),
    ("2605.30280", "Qwen-VLA Unifying Vision-Language-Action Modeling across Tasks, Environments, and Robot Embodiments"),
]


def check_pdf(path):
    with path.open("rb") as stream:
        header = stream.read(5)
        stream.seek(max(0, path.stat().st_size - 1024))
        if header != b"%PDF-" or b"%%EOF" not in stream.read():
            raise ValueError(f"PDF 文件不完整或格式错误，请检查 {path}")


def check_coco(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != COCO_SHA256:
        raise ValueError(f"COCO128 压缩包校验失败，请检查 {path}")


def fetch(url, target, validate):
    """下载并校验后再落盘，使中断的下载不会在下次被当成有效文件。"""
    if target.exists():
        validate(target)
        return
    print(f"下载 {target.name}", flush=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        temp = Path(folder) / target.name
        with urlopen(url, timeout=90) as response, temp.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        validate(temp)
        temp.replace(target)


def prepare_images(root):
    destination = root / "images"
    destination.mkdir(parents=True, exist_ok=True)
    archive = root / "coco128.zip"
    fetch(COCO_URL, archive, check_coco)
    with ZipFile(archive) as zipped:
        names = [
            name for name in zipped.namelist()
            if re.fullmatch(r"coco128/images/train2017/[0-9]{12}\.jpg", name)
        ]
        if len(names) != 128:
            raise ValueError(f"压缩包中只有 {len(names)} 张匹配的图片")
        for name in names:
            path = destination / Path(name).name
            data = zipped.read(name)
            if path.exists():
                if path.read_bytes() != data:
                    raise ValueError(f"同名文件内容不同，已保留原文件 {path}，可用 --output 指定其他目录")
                continue
            with path.open("xb") as output:
                output.write(data)
    print(f"图片已就绪 {destination} (128)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", type=int, default=8, help="下载前 N 篇，范围 0 到 50，默认 8")
    parser.add_argument("--no-images", action="store_true", help="跳过 COCO128")
    parser.add_argument("--output", type=Path, default=Path("data"), help="数据目录，默认 data")
    args = parser.parse_args()
    if not 0 <= args.papers <= len(PAPERS):
        parser.error("--papers 应在 0 到 50 之间")
    if args.papers == 0 and args.no_images:
        parser.error("请至少选择一种数据")

    errors = 0
    if not args.no_images:
        try:
            prepare_images(args.output)
        except (OSError, HTTPException, ValueError, BadZipFile) as exc:
            print(f"COCO128 下载失败，{exc}", file=sys.stderr)
            errors += 1
    if args.papers:
        directory = args.output / "papers"
        directory.mkdir(parents=True, exist_ok=True)
        ready = 0
        next_request = 0.0
        for paper_id, title in PAPERS[:args.papers]:
            path = directory / f"{title}.pdf"
            try:
                if not path.exists():
                    time.sleep(max(0, next_request - time.monotonic()))
                    next_request = time.monotonic() + 3.2
                fetch(f"https://arxiv.org/pdf/{paper_id}", path, check_pdf)
                ready += 1
            except (OSError, HTTPException, ValueError) as exc:
                print(f"arXiv {paper_id} 下载失败，{exc}", file=sys.stderr)
                errors += 1
        print(f"论文已就绪 {directory} ({ready}/{args.papers})")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
