# Tăng cường ảnh thiếu sáng (Low-light Image Enhancement)

Đồ án môn Xử lý ảnh và ứng dụng.

## 1. Bài toán

- **Input:** ảnh RGB chụp thiếu sáng `I_low ∈ [0,1]^{H×W×3}` (tối, nhiễu, màu nhạt).
- **Output:** ảnh `Î = f_θ(I_low)` có độ sáng, màu sắc, độ sạch nhiễu gần với ảnh chụp đủ sáng `I_gt`.
- Mô hình Retinex: `I = R ⊙ L` (R: phản xạ, đặc trưng của vật thể; L: chiếu sáng). Tăng sáng = ước lượng L rồi khôi phục R, đồng thời khử nhiễu bị khuếch đại.
- Mục tiêu học: `θ* = argmin_θ E_(I_low, I_gt) [ ℒ(f_θ(I_low), I_gt) ]`.

Thách thức: nhiễu bị khuếch đại khi tăng sáng; ánh sáng không đều (vùng sáng dễ bị cháy); màu bị lệch hoặc nhạt; dữ liệu cặp ít.

Các phương pháp khảo sát: HE, CLAHE, gamma (cổ điển); LIME (Retinex, tối ưu bản đồ chiếu sáng); Zero-DCE (học đường cong, không cần ảnh cặp); RetinexNet / KinD / Retinexformer (học sâu theo Retinex, có giám sát).

## 2. Phương pháp: Retinex-guided U-Net

```
I_low ──► L₀ = blur(maxpool(max_c I_low)) ──► IlluminationNet ──► L = L₀·exp(0.7·tanh(ΔL))   (L trong [0.5·L₀, 2·L₀])
  │                                                                │
  │                         base = clamp(I_low / L)  ◄─────────────┘     (ảnh Retinex thô: sáng nhưng nhiễu)
  │                                │
  └──► U-Net 3 tầng [I_low, base, L] ──► g (log-gain), r (residual)
                                   │
                       Î = clamp(base · exp(g) + r)
```

- **Nhánh chiếu sáng:** prior giống LIME (max theo kênh màu, làm mượt); mạng nhỏ chỉ được chỉnh trong khoảng ×0.5..×2 quanh prior để bản đồ chiếu sáng luôn có ý nghĩa vật lý.
- **U-Net khôi phục** (ResBlock + channel attention, tổng 5.09M tham số) học phần mà Retinex thô làm sai: khử nhiễu, sửa màu, chỉnh độ sáng cục bộ. Lớp cuối khởi tạo bằng 0 nên lúc bắt đầu train mô hình chính là Retinex thô.
- **Loss:** Charbonnier + 0.5·(1−SSIM) + 0.1·VGG perceptual + 1.0·góc màu (1−cos RGB) + 2.0·L1 sắc độ CbCr + 0.5·thống kê độ sáng theo patch + 0.01·TV(L).
- **Augmentation:** crop 256, lật, xoay 90°, cặp đồng nhất (ảnh sáng → giữ nguyên, p=0.1), thay đổi phơi sáng ×[0.6, 1.5]; bước fine-tune thêm thay đổi độ bão hòa ×[0.6, 1.6].
- **Train:** AdamW, warmup + cosine, EMA 0.999, AMP; chọn checkpoint theo `PSNR − 20·LPIPS` trên val.

## 3. Thực nghiệm

### Dữ liệu và giao thức

| Mô hình | Train | Val | Test |
|---|---|---|---|
| A (LOL-v1) | LOL `our485` 90% (437 cặp) | 10% còn lại (48 cặp, seed 42) | LOL `eval15` (15 cặp) |
| B (LOL-v2) | LOL-v2 Real + Synthetic train 90% | 10% còn lại | LOL-v2 Real test (100 cặp) |
| Không tham chiếu | – | – | DICM (64 ảnh thật, không có GT) |

Kiểm tra trùng lặp bằng so khớp ảnh thu nhỏ 32×32 (`results/data_check.txt`): LOL-v2 Real test trùng 91/100 cảnh với LOL `our485`, nên **các model train trên LOL-v1 không được đánh giá trên LOL-v2 test**; LOL-v2 test không trùng với LOL-v2 train.

Metric: PSNR, SSIM, LPIPS (có tham chiếu); NIQE (không tham chiếu); colorfulness (Hasler–Süsstrunk) và p99 độ sáng để phát hiện màu nhạt / cháy sáng.

### Kết quả LOL-v1 (eval15)

| Phương pháp | PSNR ↑ | PSNR GT-mean ↑ | SSIM ↑ | LPIPS ↓ | Colorfulness (GT 46.2) | Thời gian/ảnh |
|---|---|---|---|---|---|---|
| Input | 7.77 | 18.75 | 0.191 | 0.560 | 8.1 | – |
| Gamma (γ=0.4) | 14.59 | 22.22 | 0.621 | 0.351 | 25.2 | 3 ms |
| HE | 15.56 | 17.27 | 0.397 | 0.475 | 58.0 | 2 ms |
| CLAHE | 9.13 | 18.95 | 0.357 | 0.503 | 7.8 | 3 ms |
| LIME | 16.65 | 18.77 | 0.432 | 0.425 | 65.9 | 2.2 s (CPU) |
| Zero-DCE | 17.84 | 21.22 | 0.558 | 0.353 | 47.1 | 55 ms |
| Ours v1 (Zero-DCE + L1/SSIM) | 18.64 | 22.05 | 0.653 | 0.286 | 40.4 | 39 ms |
| Ours A, trước fine-tune màu | 22.53 | 26.40 | **0.849** | 0.130 | 29.7 | 150 ms |
| **Ours A** | **22.68** | **26.59** | 0.848 | **0.124** | 31.4 | 170 ms |
| Ours B (train LOL-v2)* | 21.28 | 25.65 | 0.829 | 0.151 | 29.5 | 60 ms |

\* 1/15 ảnh eval15 (79.png) trùng cảnh với LOL-v2 train. PSNR GT-mean: nhân ảnh kết quả với `mean(GT)/mean(Î)` trước khi tính PSNR, để tách sai số độ sáng toàn cục (độ sáng "đúng" của ảnh đủ sáng vốn không xác định duy nhất) khỏi chất lượng khôi phục; áp dụng giống nhau cho mọi phương pháp.
Thời gian học sâu đo trên Apple M3 Pro (MPS), ảnh 600×400.

### Kết quả LOL-v2 Real (test, 100 ảnh)

| Phương pháp | PSNR ↑ | PSNR GT-mean ↑ | SSIM ↑ | LPIPS ↓ | Độ sáng TB (GT 0.37) |
|---|---|---|---|---|---|
| Input | 9.72 | 18.85 | 0.196 | 0.520 | 0.06 |
| Gamma (γ=0.4) | 18.75 | 23.17 | 0.661 | 0.319 | 0.27 |
| HE | 15.13 | 17.39 | 0.394 | 0.473 | 0.40 |
| CLAHE | 11.54 | 21.41 | 0.420 | 0.424 | 0.11 |
| LIME | 15.35 | 18.24 | 0.403 | 0.447 | 0.42 |
| **Ours B** | **20.07** | **28.11** | **0.848** | **0.149** | 0.46 |

Tham chiếu (số liệu do paper Retinexformer, ICCV 2023, tổng hợp; không chạy lại): RetinexNet 15.47 / 0.567, KinD 14.74 / 0.641, EnlightenGAN 18.23 / 0.617, Retinexformer 22.80 / 0.840 (PSNR / SSIM).
Zero-DCE và Ours A không có trong bảng này vì train trên LOL-v1 (trùng 91/100 cảnh test).

Ours B sáng hơn GT (0.46 so với 0.37) nhưng trên tập val của LOL-v2 Real độ sáng đã khớp GT (0.445 so với 0.435): ảnh "đủ sáng" của tập test tối hơn hẳn tập train/val. Sau khi chuẩn hóa độ sáng, Ours B hơn baseline tốt nhất 4.9 dB.

### Kết quả DICM (không có GT)

| Phương pháp | NIQE ↓ | Độ sáng TB | Colorfulness |
|---|---|---|---|
| Input | 4.25 | 0.32 | 37.6 |
| Gamma | 3.88 | 0.53 | 36.0 |
| HE | 3.76 | 0.41 | 54.1 |
| CLAHE | 3.81 | 0.35 | 37.5 |
| LIME | 3.92 | 0.58 | 72.5 |
| Zero-DCE | 5.01 | 0.72 | 46.4 |
| Ours v1 | 3.75 | 0.61 | 52.2 |
| Ours A | 3.94 | 0.40 | 41.0 |
| **Ours B** | **3.66** | 0.40 | 47.4 |

DICM có nhiều ảnh vốn đã đủ sáng: Ours giữ nguyên độ sáng những ảnh này (TB 0.40), còn Zero-DCE đẩy lên 0.72 (cháy sáng). NIQE chỉ đo thống kê "độ tự nhiên", không phạt nhiễu màu nên HE/LIME vẫn có điểm tốt dù nhìn rất nhiễu (xem `results/qa/`).

### Ablation

Mỗi cấu hình bỏ một thành phần, cùng ngân sách 8000 iteration trên LOL-v1, cùng GPU (Kaggle T4), 1 seed. Chạy lặp lại cấu hình đầy đủ trên máy khác (Mac, MPS) cho 21.32 dB so với 21.17 dB, nên chênh lệch dưới khoảng 0.15 dB xem như nhiễu.

| Cấu hình | LOL PSNR ↑ | SSIM ↑ | LPIPS ↓ | Colorfulness (GT 46.2) | DICM NIQE ↓ | DICM: độ sáng ảnh vốn sáng (input 0.51) |
|---|---|---|---|---|---|---|
| Đầy đủ | 21.17 | 0.822 | 0.159 | 27.8 | 3.91 | 0.51 |
| Bỏ Retinex prior (U-Net thuần) | 20.63 | 0.815 | 0.179 | 24.0 | 4.14 | 0.51 |
| Bỏ VGG perceptual | 21.30 | 0.821 | 0.168 | 28.0 | 3.87 | – |
| Bỏ loss màu (góc màu + sắc độ) | 20.87 | 0.821 | 0.167 | 25.2 | 3.87 | – |
| Bỏ augmentation (cặp đồng nhất + phơi sáng) | 21.33 | 0.826 | 0.150 | 29.4 | 4.18 | 0.58 |

- **Retinex prior** đóng góp nhiều nhất: bỏ đi giảm 0.54 dB, LPIPS tăng 0.020, ảnh nhạt màu hơn.
- **Loss màu**: bỏ đi giảm 0.29 dB và độ rực màu (27.8 → 25.2).
- **VGG**: PSNR gần như không đổi nhưng LPIPS tệ hơn (0.159 → 0.168), đúng vai trò của loss cảm nhận.
- **Augmentation** không giúp trên LOL (ảnh test đều rất tối, chênh lệch nằm trong mức nhiễu) nhưng cần cho ảnh thật: không có nó, 25 ảnh DICM vốn đã sáng bị đẩy sáng 0.51 → 0.58 (10/25 ảnh vượt 0.6 so với 4/25), mất màu bầu trời (`results/figures/ablation_dicm.png`); NIQE 3.91 → 4.18.

Hình: `results/figures/ablation_lol.png`, `ablation_dicm.png`, `training_curves_ablation.png`.

### Kiểm tra bằng mắt

Mỗi lần train xong đều xuất contact sheet cho bộ QA cố định (6 ảnh LOL, 6 ảnh LOL-v2, 6 ảnh DICM) và crop 100% vùng tối nhất:
`python -m src.qa --stage <tên> --methods input lime --ckpt A=checkpoints/v2_lolv1_ft/best.pth`

### Bài học: PSNR cao chưa chắc đẹp

Bản v1 (Zero-DCE + loss L1/SSIM + khử nhiễu NLM) có PSNR cao hơn mọi baseline nhưng nhìn xám đục, bạc màu, bệt. Nguyên nhân: mạng đường cong 79K tham số chỉ chỉnh được độ sáng, không khử nhiễu hay sửa màu được; loss L1/SSIM thuần cho ra ảnh "trung bình an toàn". Bản hiện tại thêm loss cảm nhận (VGG), loss màu và quy trình kiểm tra bằng mắt sau mỗi lần train.

### Phân tích màu

Model A cho màu nhạt hơn GT trên LOL eval15 (31.4 so với 46.2), nhưng trên tập val (cùng phân phối với train) màu đã khớp GT (32.4 so với 34.2). Nguyên nhân là GT của 15 ảnh test rực màu hơn hẳn tập train (colorfulness GT: train 28.9, test 46.2). Thử ước lượng độ bão hòa đúng từ ảnh đầu vào (tỉ lệ sắc độ/độ sáng, bất biến theo chiếu sáng theo Retinex) cho hệ số tương quan ≈ 0 với giá trị thật, nên không có cách sửa hợp lệ mà không nhìn tập test. Fine-tune với augmentation độ bão hòa giúp model giữ màu của đầu vào tốt hơn (29.7 → 31.4, PSNR +0.15 dB, LPIPS −0.006).

## 4. Kết luận và hướng phát triển

**Kết luận**

- Kết hợp prior Retinex (cổ điển, có ý nghĩa vật lý) với U-Net học phần dư cho kết quả tốt nhất trên cả ba bộ dữ liệu: LOL-v1 22.68 dB / LPIPS 0.124 (Zero-DCE 17.84 / 0.353), LOL-v2 Real SSIM 0.848, PSNR GT-mean 28.11 (baseline tốt nhất 23.17), DICM NIQE 3.66 (tốt nhất).
- Khác các phương pháp cổ điển, mô hình khử nhiễu và giữ màu cùng lúc với tăng sáng, và không tăng sáng ảnh vốn đã đủ sáng.
- Metric phải đi kèm kiểm tra bằng mắt: bản v1 có PSNR cao hơn mọi baseline nhưng nhìn kém nhất.

**Hạn chế**

- Màu nhạt hơn GT trên LOL eval15 (GT tập này rực hơn tập train); độ sáng cao hơn GT trên LOL-v2 test (GT tập này tối hơn tập train). Độ sáng / độ bão hòa "đúng" vốn không xác định duy nhất từ ảnh tối.
- Vùng cực tối: chi tiết nhỏ (vân gỗ, hàng ghế xa) bị làm mượt vì thông tin gần như bị nhiễu che mất.
- Ảnh đêm cực tối ngoài trời (DICM): Model B nâng sáng bầu trời và ám vàng xanh.
- Ablation chỉ chạy 1 seed, ngân sách ngắn (8000 iteration).

**Hướng phát triển**

- Cho người dùng điều khiển mức sáng / độ bão hòa đích (điều kiện hóa mạng theo độ sáng mong muốn), giải quyết tính không xác định của độ sáng.
- Kiến trúc mạnh hơn (transformer như Retinexformer) hoặc mô hình khuếch tán để khôi phục chi tiết vùng cực tối.
- Học trên dữ liệu RAW hoặc thêm ảnh ban đêm ngoài trời; lượng tử hóa để chạy trên điện thoại.
- Khảo sát người xem (bộ ảnh mù đã chuẩn bị trong `results/user_study/`).

## Cấu trúc

```
configs/                     cấu hình (v2_lolv1, v2_lolv1_ft, v2_lolv2; zerodce, ours* là bản v1)
src/models/retinex_unet.py   mô hình chính
src/models/dce_net.py        Zero-DCE (baseline)
src/losses.py                loss
src/datasets.py              đọc LOL / LOL-v2, augment
src/classical.py             HE, CLAHE, gamma, LIME
src/metrics.py               PSNR, SSIM, LPIPS, colorfulness, ...
src/qa.py                    contact sheet kiểm tra bằng mắt
train.py / train_dce.py      huấn luyện (Retinex U-Net / Zero-DCE)
evaluate.py                  đánh giá -> results/metrics.csv
demo.py                      demo web (Gradio)
scripts/                     chuẩn bị LOL-v2, ablation, hình, khảo sát người xem, chạy trên Kaggle
weights/                     VGG16 (perceptual loss), AlexNet (LPIPS) để chạy không cần internet
```

## Cài đặt và chạy

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# dữ liệu (Kaggle): soumikrakshit/lol-dataset -> data/LOL ; tanhyml/lol-v2-dataset -> data/raw
python scripts/prepare_lolv2.py

# train (nên dùng GPU; trên Kaggle: python scripts/kaggle/push.py --runs configs/v2_lolv1.yaml)
python train.py --config configs/v2_lolv1.yaml
python train.py --config configs/v2_lolv1_ft.yaml          # fine-tune màu từ checkpoint trên
python train.py --config configs/v2_lolv2.yaml

# đánh giá
python evaluate.py --methods input gamma he clahe lime --save_images
python evaluate.py --methods zerodce ours_A --ckpt checkpoints/zerodce/best.pth checkpoints/v2_lolv1_ft/best.pth --save_images
python evaluate.py --methods ours_B --ckpt checkpoints/v2_lolv2/best.pth --data_root data/LOLv2_real --save_images
python evaluate.py --methods lime ours_A --ckpt checkpoints/v2_lolv1_ft/best.pth --folder data/DICM --niqe

# ablation, hình, khảo sát người xem
bash scripts/run_ablation.sh 8000
python scripts/make_figures.py --methods input he lime zerodce ours_A --runs v2_lolv1 v2_lolv1_ft
python scripts/make_user_study.py --methods lime zerodce ours_v1 ours_A_ft --img_root results/images/LOL-test --out results/user_study/lol
python scripts/score_user_study.py --answers answers.csv --key results/user_study/lol/key.json

# demo
python demo.py
```
