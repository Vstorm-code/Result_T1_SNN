# Kết quả Kiểm chứng Độc lập trên Google Colab — NVIDIA Tesla T4 (`03b A–F`)

Thư mục này lưu nguyên vẹn kết quả chạy tái lập & kiểm chứng **toàn bộ 6 phần Ablation & Robustness (`A–F`, 25 epochs/cấu hình)** của mô hình SNN-ECG (`256 → 256 → 5`, không bias, `T = 32`, `K_SHIFT = 3`, `Soft Reset`, `QAT INT8 / INT16`) trên **Google Colab Cloud GPU**.

---

## 1. Thông tin môi trường & lệnh chạy

- **Ngày hoàn tất:** `27/12/2026` (`2026-12-27T10:00:51`)
- **Thiết bị:** **NVIDIA Tesla T4** (`cuda`, Google Colab)
- **Phiên bản:** `PyTorch 2.14.1+cu130` · `Python 3.13.18`
- **Tổng thời gian `03b`:** `5,818 giây` (**~97 phút**)
- **Bộ hạt giống (Section A):** `42, 100, 2026, 7, 99`
- **Lệnh thực thi:**
  ```bash
  python -u 04_Source_Code_Python/03b_ablation_and_robustness.py --sections A,B,C,D,E,F --epochs 25
  ```
- **Tệp trong thư mục:**
  - `ablation_and_robustness_report.json` — Báo cáo định lượng đầy đủ (6 phần `A–F`, nguyên bản từ Colab Tesla T4).
  - `ablation_and_robustness.png` — Biểu đồ tổng hợp 6 ô `A–F`.
  - *(Không ghi đè file gốc `03_Ket_Qua_Demo/ablation_and_robustness_report.json` chạy trên RTX 4060 Laptop GPU.)*

---

## 2. Tóm tắt kết quả chính (Colab Tesla T4)

| Mục | Nội dung | Kết quả nổi bật (`Test_Full = 51,827` nhịp) | Overflows |
| :--- | :--- | :--- | :---: |
| **A. 5 Seeds** (`1,635s`) | `42, 100, 2026, 7, 99` | `Val`: **91.16% ± 0.43%** / MF1 **59.64% ± 1.41%**<br>`Test_Full`: **90.49% ± 1.42%** / MF1 **64.29% ± 2.12%**<br>DPES Saved: **57.65% ± 3.74%** (`30,243 ± 2,805` ACs/nhịp) · **5/5 chọn `θ = 2`** | **0** |
| **B. Neuron** (`1,523s`) | `IF` vs `LIF K=1..4` & `Hard/Soft` (seed 42) | **`LIF K=3 Soft` đứng số 1 trên Val (`60.12%` MF1)**, Test **91.43% / 66.27%** (`29,235` ACs)<br>Vượt `IF` (`87.66% / 59.56%`, `40,217` ACs) và `Hard Reset` (`90.35% / 63.14%`) | **0** |
| **C. QAT vs PTQ** (`1,008s`) | `INT8 / INT6 / INT4` (seed 42) | `INT8`: QAT **91.43% / 66.27%** > PTQ `90.99% / 65.79%` (thắng cả Val lẫn Test)<br>`INT6`: QAT **88.00% / 64.52%** vs PTQ `88.15% / 64.16%`<br>`INT4`: QAT **90.65% / 63.76%** (`Val MF1 59.01%`) vs PTQ `92.38% / 68.20%` (`Val MF1 57.75%`)* | **0** |
| **D. `ENC_GATE`** (`1,276s`) | `0, 6, 12, 18, 24` (seed 42) | `gate = 12, 18, 24` đạt Test Acc **91.25%–91.78%** và giảm mạnh AC (`29.2k → 24.4k`) so với `gate = 0, 6` (`86.92%–87.90%`) | **0** |
| **E. Nhiễu** (`265s`) | `50Hz + 0.3Hz + EMG` (`Clean → 5 dB`) | Tại **`SNR = 5 dB`**: model khóa `export_vivado` đạt **93.32% / 66.01% MF1**, `LIF` train mới **92.07% / 61.07%**, trong khi `IF` sụp còn **52.23% MF1** | **0** |
| **F. Auto-QRS** (`111s`) | Pan-Tompkins nhân quả (23 BN Test) | `QRS Se = 99.77%` (`TP=51,710, FN=117`), `PPV = 99.84%` (`FP=82`), `E2E Acc = 87.99%`<br>Riêng 22 BN DS2 không tạo nhịp: **89.10%** · `#233`: **98.34%** · `#107` paced lệch `38.33 ms`: `62.31%` | **0** |

*\*Ghi chú khoa học:* Mọi quyết định chọn cấu hình chỉ dựa trên tập **Validation** (không dùng Test): `LIF K=3 Soft` đạt `Val MF1` cao nhất bảng B (`60.12%`, trong khi `K=1` thấp nhất `57.44%`), và `QAT INT4` thắng `PTQ INT4` trên Val (`59.01%` vs `57.75%`, đồng thời PTQ 4-bit dao động rất mạnh giữa `57.48%` trên RTX 4060 và `92.38%` trên T4).

---

## 3. Đối chiếu nhanh với các nền tảng khác

- **So với RTX 4060 gốc (`03_Ket_Qua_Demo/ablation_and_robustness_report.json`):** Trung bình `5 seeds` chồng lấp hoàn toàn trong `1σ` (`Test_Full` T4 `90.49% ± 1.42%` vs RTX 4060 `91.60% ± 0.79%`; `Val INT16` T4 `91.15% ± 0.44%` vs RTX 4060 `91.35% ± 0.18%`).
- **So với Kaggle Tesla T4 (`seed = 42`):** Trùng khớp **100% từng chữ số thập phân** (`Best Epoch = 9`, `VTH1/2 = 134/287`, `HidSparsity = 96.95%`, `Val INT16 Full-T = 91.28% / 60.09%`, `0` overflow).

## 4. Biểu đồ tổng hợp

![Ablation and Robustness A-F on Google Colab Tesla T4](./ablation_and_robustness.png)
