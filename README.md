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
python train.py --config configs/ours_final.yaml

# đánh giá
python evaluate.py --methods zerodce ours --ckpt checkpoints/zerodce/best.pth checkpoints/ours/best.pth --save_images
python evaluate.py --methods ours --ckpt checkpoints/ours/best.pth --denoise --save_images

# ablation + hình
bash scripts/run_ablation.sh 50
python scripts/make_figures.py --methods input he lime zerodce ours ours+dn

# demo
python demo.py --ckpt checkpoints/ours_final/best.pth
```

## Dữ liệu

| Tập | Nguồn | Số ảnh |
|---|---|---|
| Train | LOL `our485` (90%) | 437 cặp |
| Val | LOL `our485` (10%, seed 42) | 48 cặp |
| Test | LOL `eval15` | 15 cặp |

## Kết quả (LOL eval15)

| Phương pháp | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Thời gian/ảnh |
|---|---|---|---|---|
| Input | 7.77 | 0.191 | 0.560 | – |
| Gamma (γ=0.4) | 14.59 | 0.621 | 0.351 | 2 ms |
| HE | 15.56 | 0.397 | 0.475 | 1 ms |
| CLAHE | 9.13 | 0.357 | 0.503 | 3 ms |
| LIME | 16.65 | 0.432 | 0.425 | 2.1 s |
| Zero-DCE | 17.84 | 0.558 | 0.353 | 50 ms |
| Ours | 18.64 | 0.653 | **0.286** | 50 ms |
| Ours + khử nhiễu | **18.83** | **0.722** | 0.307 | 160 ms |

Ablation (50 epoch, mỗi dòng đổi một yếu tố so với cấu hình đầy đủ): xem `results/ablation/metrics.csv`.
Bỏ SSIM loss giảm 1.08 dB, thêm exposure loss giảm 0.82 dB, bỏ color loss tăng 0.26 dB nên cấu hình cuối (`configs/ours_final.yaml`) không dùng color loss.

Hình minh họa: `results/figures/comparison.png`, `results/figures/training_curves.png`.

## Kiểm tra tổng quát hóa

**LOL-v2 Real (test):** 91/100 ảnh trùng cảnh với LOL v1 (79 ảnh nằm trong tập train của nhóm), nên chỉ dùng 9 ảnh không trùng (`data/LOLv2_clean`, kiểm tra bằng so khớp ảnh thu nhỏ 32×32).

| Phương pháp | PSNR ↑ | SSIM ↑ | LPIPS ↓ | NIQE ↓ |
|---|---|---|---|---|
| HE | 13.99 | 0.249 | 0.654 | 10.70 |
| LIME | 14.78 | 0.262 | 0.650 | 10.29 |
| Zero-DCE | 16.15 | 0.376 | 0.559 | 10.27 |
| Ours | 16.83 | 0.438 | 0.506 | 9.37 |
| Ours + khử nhiễu | **17.24** | **0.630** | **0.417** | **7.69** |

**DICM (64 ảnh thật, không có GT, ánh sáng không đều):**

| Phương pháp | NIQE ↓ | Độ sáng TB | Entropy |
|---|---|---|---|
| Input | 4.25 | 0.32 | 6.52 |
| HE | 3.76 | 0.41 | 7.15 |
| LIME | 3.92 | 0.58 | 7.16 |
| Zero-DCE | 5.01 | 0.72 | 5.15 |
| Ours | **3.75** | 0.61 | 6.72 |
| Ours + khử nhiễu theo hệ số khuếch đại | 4.50 | 0.61 | 6.70 |
| Ours + khử nhiễu đều | 5.41 | 0.61 | 6.58 |

Trên ảnh có ánh sáng không đều, khử nhiễu theo hệ số khuếch đại giữ được chi tiết ở vùng sáng nên tốt hơn hẳn khử nhiễu đều (NIQE 4.50 so với 5.41). Hạn chế: model học trên LOL (ảnh rất tối) nên với ảnh vốn đã đủ sáng vẫn tăng sáng quá mức (`results/figures/dicm.png`).
