"""Web demo: upload a dark photo and compare methods side by side.

    python demo.py
    python demo.py --ckpt_a checkpoints/v2_lolv1_ft/best.pth --ckpt_b checkpoints/v2_lolv2/best.pth

Ours (A) is trained on LOL-v1, Ours (B) on LOL-v2 Real + Synthetic.
"""
import argparse
import os
import time

import cv2
import gradio as gr
import numpy as np

from src.classical import clahe, histogram_equalization, lime
from src.datasets import list_images
from src.utils import enhance_np, get_device, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_a", default="checkpoints/v2_lolv1_ft/best.pth")
    ap.add_argument("--ckpt_b", default="checkpoints/v2_lolv2/best.pth")
    ap.add_argument("--zerodce", default="checkpoints/zerodce/best.pth")
    ap.add_argument("--max_side", type=int, default=1200)
    ap.add_argument("--samples", default="samples")
    args = ap.parse_args()

    device = get_device()
    model_a = load_model(args.ckpt_a, device)
    model_b = load_model(args.ckpt_b, device)
    zdce = load_model(args.zerodce, device) if os.path.exists(args.zerodce) else None

    def run(img):
        if img is None:
            return [None] * 6 + [""]
        h, w = img.shape[:2]
        s = min(1.0, args.max_side / max(h, w))
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        x = img.astype(np.float32) / 255.0
        t0 = time.time()
        ours_b = enhance_np(model_b, x, device)
        t_ours = time.time() - t0
        outs = [histogram_equalization(x), clahe(x), lime(x),
                enhance_np(zdce, x, device) if zdce is not None else None,
                enhance_np(model_a, x, device), ours_b]
        outs = [None if o is None else (np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8) for o in outs]
        info = f"Kích thước {x.shape[1]}×{x.shape[0]}, Ours xử lý trong {t_ours * 1000:.0f} ms"
        return outs + [info]

    with gr.Blocks(title="Low-light enhancement") as app:
        gr.Markdown("## Tăng cường ảnh thiếu sáng")
        with gr.Row():
            inp = gr.Image(label="Ảnh đầu vào", type="numpy", height=360)
            with gr.Column():
                btn = gr.Button("Tăng cường", variant="primary")
                info = gr.Markdown()
        with gr.Row():
            o1 = gr.Image(label="HE")
            o2 = gr.Image(label="CLAHE")
            o3 = gr.Image(label="LIME")
        with gr.Row():
            o4 = gr.Image(label="Zero-DCE")
            o5 = gr.Image(label="Ours (A, train LOL-v1)")
            o6 = gr.Image(label="Ours (B, train LOL-v2)")
        samples = list_images(args.samples) if os.path.isdir(args.samples) else []
        if samples:
            gr.Examples(examples=[[p] for p in samples], inputs=inp, label="Ảnh mẫu")
        btn.click(run, [inp], [o1, o2, o3, o4, o5, o6, info])
    app.launch()


if __name__ == "__main__":
    main()
