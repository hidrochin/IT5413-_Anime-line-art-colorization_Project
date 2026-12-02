# Model A Progress & Ablation Notes (`gan` → `gan_scft`)

Tài liệu ghi lại kết quả baseline **Model A (`gan`, `gan_nodrop`)** và các thay đổi nâng cấp sang **Model A+ (`gan_scft`)** để so sánh định lượng trước/sau.

---

## 1. Baseline Model A (`configs/gan.yaml`)

- **Kiến trúc:** Reference-conditioned pix2pix GAN (`UnetGenerator` 8 tầng nhận `[S; R]` 4 kênh, ~54.4M params; `PatchDiscriminator` 70×70, ~2.8M params).
- **Huấn luyện:** `60,000` steps (`batch_size = 16`, Adam `lr = 2e-4`, giảm tuyến tính từ step `30,000`), `lambda_l1 = 100.0`, `lambda_vgg = 10.0`, `gpu_warp = true`, `amp = true` trên Kaggle Tesla T4.
- **Hội tụ:** `loss_l1: 0.315 → 0.119`, `val_l1 = 0.122`, `val_lpips = 0.131` (step `60,000`).
- **Tốc độ inference (Tesla T4, 1 NFE):** `~0.0056 s/ảnh` (`gan`), `~0.0055 s/ảnh` (`gan_nodrop`) — nhanh gấp ~70× Model B (`flow`, `0.395 s`) và ~440× Model C (`controlnet`, `2.454 s`).

### Kết quả Baseline Model A (đã lưu trong `results/gan_*.csv`)

#### Self-reference (`579` ảnh × `5` seeds)
| Model | PSNR ↑ | SSIM ↑ | MS-SSIM ↑ | LPIPS ↓ | FID ↓ | KID ↓ | FD-DINOv2 ↓ | Diversity | Edge F1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gan` (dropout on) | 20.82 | 0.785 | 0.862 | 0.132 | 31.90 | 0.0074 | 312.50 | 0.0158 | 0.895 |
| `gan_nodrop` (dropout off) | 20.94 | 0.787 | 0.865 | 0.130 | 31.12 | 0.0068 | 309.80 | ~0.0000 | 0.894 |
| **`gan_scft`** *(step 38k, EMA)* | **22.92** | **0.833** | **0.920** | **0.083** | **23.39** | **0.0027** | **216.69** | 0.0023 | 0.895 |

#### Cross-reference (`600` ảnh × `5` seeds)
| Model | FID ↓ | KID ↓ | FD-DINOv2 ↓ | Color Dist ↓ | CLIP Sim ↑ | Diversity | Edge F1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gan` | 78.93 | 0.0420 | 522.42 | **0.392** | 0.766 | 0.0433 | 0.867 |
| **`gan_scft`** *(step 38k, EMA)* | **69.11** | **0.0288** | **447.31** | 0.417 | **0.780** | 0.0124 | **0.879** |

#### Shuffled-reference (`579` ảnh × `5` seeds)
| Model | FID ↓ | KID ↓ | FD-DINOv2 ↓ | Diversity | Edge F1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gan` | 49.85 | 0.0221 | 374.48 | 0.0249 | 0.915 |
| **`gan_scft`** *(step 38k, EMA)* | **44.11** | **0.0135** | **308.82** | 0.0067 | **0.922** |

### Nhận xét từ Baseline
- **Điểm mạnh:** Bám nét vẽ cực tốt (`Edge F1 = 0.895`), `PSNR/SSIM` cao ở `self_ref`, tốc độ siêu nhanh (`5.6 ms/ảnh`). Ablation `gan_nodrop` xác nhận Dropout là nguồn ngẫu nhiên duy nhất của pix2pix (`Diversity` giảm từ `0.0158` xuống `4.6e-10`).
- **Điểm yếu cần cải thiện:**
  1. Ở `cross_ref`, `FID = 78.93`, `FD-DINOv2 = 522.42`, `CLIP Sim = 0.766` (kém hơn Model B và C) vì ghép kênh `[S; R]` chỉ dùng tích chập cục bộ, khó dóng màu khi ảnh tham chiếu khác tư thế/góc mặt.
  2. `lambda_l1 = 100` quá nặng khiến ảnh hơi mờ và `FD-DINOv2` cao (`312.50` ở `self_ref`).

---

## 2. Các thay đổi ở Model A+ (`configs/gan_scft.yaml`)

Giữ nguyên 100% file `configs/gan.yaml` và kết quả `results/gan_*.csv` làm baseline; mọi cải tiến được bật qua `configs/gan_scft.yaml`:

| Hạng mục | Baseline (`gan`) | Model A+ (`gan_scft`) | Mục đích |
| --- | --- | --- | --- |
| Ghép `S` và `R` | Channel concat `[S; R]` | Dual encoder + **SCFT Cross-Attention** ở `16×16` (`use_scft: true`) | Học đối ứng ngữ nghĩa giữa nét vẽ và ảnh tham chiếu khác tư thế (`cross_ref`) |
| Discriminator `D` | Conv2d thường | **Spectral Normalization** (`spectral_norm: true`) | Ổn định huấn luyện GAN |
| Trọng số `G` khi eval | Raw `G` | **EMA** (`ema_decay: 0.999`) | Ảnh mượt hơn, giảm `FID` và `FD-DINOv2` |
| Trọng số Loss | `lambda_l1 = 100`, `lambda_vgg = 10` | `lambda_l1 = 50`, `lambda_vgg = 15` | Giảm mờ do L1 quá mạnh, tăng độ sắc nét cảm nhận |
