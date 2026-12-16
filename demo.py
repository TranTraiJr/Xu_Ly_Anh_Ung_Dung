"""Simple web demo: upload a dark photo and compare methods.

    python demo.py --ckpt checkpoints/ours/best.pth
"""
import argparse
import os

import cv2
import gradio as gr
import numpy as np

from src.classical import clahe, histogram_equalization, lime
from src.datasets import list_images
from src.denoise import guided_denoise
from src.utils import enhance_np, get_device, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/ours_final/best.pth")
    ap.add_argument("--max_side", type=int, default=1200)
    ap.add_argument("--samples", default="samples")
    args = ap.parse_args()

    device = get_device()
    model = load_model(args.ckpt, device)

    def run(img, use_denoise, strength):
        if img is None:
            return [None] * 4
        h, w = img.shape[:2]
        s = min(1.0, args.max_side / max(h, w))
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        x = img.astype(np.float32) / 255.0
        ours = enhance_np(model, x, device)
        if use_denoise:
            ours = guided_denoise(ours, x, strength=strength)
        outs = [histogram_equalization(x), clahe(x), lime(x), ours]
        return [(np.clip(o, 0, 1) * 255).astype(np.uint8) for o in outs]

    with gr.Blocks(title="Low-light enhancement") as app:
        gr.Markdown("## Tăng cường ảnh thiếu sáng")
        with gr.Row():
            inp = gr.Image(label="Ảnh đầu vào", type="numpy")
            with gr.Column():
                dn = gr.Checkbox(value=True, label="Khử nhiễu theo hệ số khuếch đại")
                st = gr.Slider(3, 20, value=10, step=1, label="Độ mạnh khử nhiễu")
                btn = gr.Button("Tăng cường")
        with gr.Row():
            o1 = gr.Image(label="HE")
            o2 = gr.Image(label="CLAHE")
            o3 = gr.Image(label="LIME")
            o4 = gr.Image(label="Ours")
        samples = list_images(args.samples) if os.path.isdir(args.samples) else []
        if samples:
            gr.Examples(examples=[[p] for p in samples], inputs=inp, label="Ảnh mẫu")
        btn.click(run, [inp, dn, st], [o1, o2, o3, o4])
    app.launch()


if __name__ == "__main__":
    main()
