# Tăng cường ảnh thiếu sáng (Low-light Image Enhancement)

Đồ án môn Xử lý ảnh và ứng dụng.

## Bài toán

- **Input:** ảnh RGB chụp trong điều kiện thiếu sáng `I_low ∈ [0,1]^{H×W×3}`
- **Output:** ảnh đã tăng cường `Î = f_θ(I_low)` có độ sáng, độ tương phản, màu sắc gần với ảnh chụp đủ sáng `I_gt`.
- Theo mô hình Retinex: `I = R ⊙ L` (R: phản xạ, L: chiếu sáng).
- Mục tiêu học: `θ* = argmin_θ E_(I_low, I_gt) [ ℒ(f_θ(I_low), I_gt) ]`.

## Phương pháp

Dựa trên **Zero-DCE** (Guo et al., CVPR 2020). Thay vì sinh ảnh trực tiếp, mạng DCE-Net (7 lớp conv, ~79K tham số) dự đoán các bản đồ tham số `A_n` cho đường cong bậc hai

```
LE_n(x) = LE_{n-1}(x) + A_n(x) · LE_{n-1}(x) · (1 − LE_{n-1}(x)),   n = 1..8
```

Nhóm bổ sung:
1. **Loss có giám sát** L1 + SSIM tận dụng ảnh cặp của LOL, kết hợp các loss không tham chiếu của Zero-DCE (spatial consistency, color constancy, illumination smoothness).
2. **Khử nhiễu theo độ sáng (illumination-guided denoising):** áp dụng NLM rồi trộn với ảnh gốc theo trọng số `w = (1 − blur(max_c I_low))^γ`, tức là khử nhiễu mạnh ở vùng vốn tối (nơi nhiễu bị khuếch đại nhiều nhất) và giữ chi tiết ở vùng sáng.

```
I_low ──► DCE-Net ──► A_1..A_8 ──► áp đường cong lặp ──► Ĩ ──► khử nhiễu theo độ sáng ──► Î
   └──────────────── bản đồ tối w(I_low) ─────────────────────────┘
```

## Cấu trúc

```
configs/            cấu hình train (zerodce.yaml, ours.yaml)
src/datasets.py     đọc LOL, chia train/val, augment
src/models/         DCE-Net
src/losses.py       các hàm loss
src/classical.py    HE, CLAHE, gamma, LIME
src/denoise.py      khử nhiễu theo độ sáng
src/metrics.py      PSNR, SSIM, LPIPS, entropy
train.py            huấn luyện
evaluate.py         đánh giá, ghi results/metrics.csv
demo.py             demo web (Gradio)
scripts/            ablation, vẽ hình
notebooks/          notebook train trên Kaggle
```

## Cài đặt và chạy

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# dữ liệu LOL (Kaggle: soumikrakshit/lol-dataset) -> data/LOL/{our485,eval15}/{low,high}
kaggle datasets download -d soumikrakshit/lol-dataset -p data/raw
unzip data/raw/lol-dataset.zip -d data/raw && mv data/raw/lol_dataset data/LOL

# baseline truyền thống
python evaluate.py --methods input gamma he clahe lime --save_images

# huấn luyện
python train.py --config configs/zerodce.yaml
python train.py --config configs/ours.yaml

# đánh giá
python evaluate.py --methods zerodce ours --ckpt checkpoints/zerodce/best.pth checkpoints/ours/best.pth --save_images
python evaluate.py --methods ours --ckpt checkpoints/ours/best.pth --denoise --save_images

# ablation + hình
bash scripts/run_ablation.sh 50
python scripts/make_figures.py --methods input he lime zerodce ours ours+dn

# demo
python demo.py --ckpt checkpoints/ours/best.pth
```

## Dữ liệu

| Tập | Nguồn | Số ảnh |
|---|---|---|
| Train | LOL `our485` (90%) | 437 cặp |
| Val | LOL `our485` (10%, seed 42) | 48 cặp |
| Test | LOL `eval15` | 15 cặp |

## Kết quả

Xem `results/metrics.csv`, `results/ablation/metrics.csv` và `results/figures/`.
