# Căn chỉnh ban đầu khi đứng yên cho IMU xoay (biết trước vị trí)

Mã: `pynavego/align.py` · Ví dụ: `examples/example_static_alignment.py` ·
Monte Carlo: `docs/align_montecarlo.py`, `docs/align_nav_montecarlo.py` · Hình: `docs/align_figures.py`

## 1. Bài toán

Xe đứng yên tại vị trí đã biết chính xác (φ, λ, h). IMU quay trên bàn xoay một trục quanh trục X, Y hoặc Z
của xe, góc bàn xoay θ đọc từ encoder. Cần ước lượng tư thế xe C_nb và bias cảm biến b_g, b_a (khung cảm biến)
trước khi xe chạy, **không có GNSS**.

Đổi phép đo về khung xe (y = R(θ)·w, M·f với M = (R_k+R_k+1)/2, đúng như rời rạc hoá trong `ins_step`):

    gyro   R_k w_k = C_bn ω_ie^n + θ̇_k e + R_k b_g + nhiễu
    accel  M_k f_k = C_bn (−g^n)            + M_k b_a + nhiễu

Vế Trái Đất (ω_ie, g) **không đổi**, còn bias bị **điều chế** bởi R_k. Thành phần bias vuông góc với trục xoay e
được tách khỏi thông tin tư thế; thành phần dọc trục e không bị điều chế và chỉ giải được nhờ vị trí đã biết:

* accel dọc e: dùng độ lớn |g(φ, h)| đã biết;
* gyro dọc e: dùng thành phần ω_ie dọc e (đã biết khi biết tư thế + vĩ độ), tốc độ bàn xoay khử bằng tổng góc encoder (θ_cuối − θ_đầu)/T.

Với e = Z (thẳng đứng) cả hai điều kiện đều tốt ⇒ **quan sát được đủ 3 góc + 6 bias**. Với e nằm ngang, bias gyro dọc
trục lẫn với cos(yaw) ⇒ mơ hồ hướng (ψ ↔ 180°−ψ).

## 2. Bộ khởi tạo đề xuất — `align_static` (MAP / Gauss–Newton)

* Dùng **toàn bộ mẫu** trong cửa sổ đứng yên, trọng số từ ARW/VRW, prior Gauss cho bias theo datasheet.
* Gauss–Newton trên mô hình phi tuyến đầy đủ; khởi động đa điểm theo yaw (8 điểm) ⇒ không cần biết hướng thô.
* Trả về hiệp phương sai (nghịch đảo ma trận Fisher) = **cận Cramér–Rao**; `fusion_P0()` đưa thẳng vào EKF
  (giữ tương quan tư thế–bias, cộng thêm phương sai Gauss–Markov của bias).
* Tuỳ chọn magnetometer (cũng quay theo ⇒ tách được hard‑iron).

Với trục Z và quay đủ nhanh, sai số hướng đạt đúng cận lý thuyết:

    σ_ψ ≈ ARW / (Ω_ie · cos φ · √T)

(IMU industrial ARW 0,3°/√h, Hà Nội, T = 300 s ⇒ 4,2°.) Không bộ ước lượng nào chỉ dùng dữ liệu IMU làm tốt hơn
được; muốn tốt hơn phải giảm ARW (IMU tốt hơn) hoặc tăng T.

## 3. Kết quả Monte Carlo (40 lần, yaw ngẫu nhiên, roll/pitch ~ N(0, 2°), IMU industrial, T = 300 s)

| Cấu hình | Nghiêng RMS (°) | Hướng RMS (°) | Hướng p95 (°) | CRLB hướng (°) |
|---|---|---|---|---|
| Cố định (không xoay) | 0,43 | 65,5 | 122 | 48 |
| Quay X 36°/s | 0,036 | 52,4 | 111 | 11 (mơ hồ) |
| Quay Y 36°/s | 0,15 | 24,8 | 13 | 12,6 (mơ hồ) |
| Quay Z 6°/s | 0,0007 | 4,4 | 8,9 | 4,2 (NEES 19: rò Gauss–Markov) |
| Quay Z 18°/s | 0,0004 | 4,8 | 10,8 | 4,2 |
| **Quay Z 36°/s** | **0,0003** | **3,5** | **6,4** | **4,2** |
| Quay Z 90°/s | 0,0003 | 4,7 | 9,8 | 4,2 |
| Quay Z luân phiên ±360° | 0,0003 | 4,3 | 10,2 | 4,7 |

Theo thời gian (quay Z 36°/s): T = 60 s → 9,8°; 120 s → 6,8°; 300 s → 3,5°; 600 s → 3,0°.
Theo loại IMU (quay Z vs cố định, 300 s): tactical 1,7° vs 5,1°; consumer 7,4° vs 119°.

Bias ước lượng (quay Z): gyro ≈ 1 °/h mỗi trục (cả trục z), accel ≈ 0,003 mg mỗi trục; khi cố định, bias accel
ngang không tách được (≈ 5 mg ⇒ nghiêng sai ≈ 0,4°).

## 4. Dẫn đường sau căn chỉnh (12 lần, đứng yên 300 s rồi chạy 300 s không GNSS)

| Bộ khởi tạo | Chỉ IMU: hướng RMS | Chỉ IMU: sai số ngang (trung vị / p90) | + Mag (lệch từ thiên 1°): sai số ngang |
|---|---|---|---|
| Cố định + căn chỉnh cổ điển | 72° | 2,5 km / 3,7 km | 12,8 km (EKF không hội tụ) |
| **Quay Z + MAP (`align_static`)** | **3,7°** | **348 m / 921 m** | 211 m |
| Quay Z + MAP + EKF ZUPT | 4,8° | 440 m / 963 m | 194 m |
| Khởi tạo "biết trước" của repo (sai 1° lấy từ đáp án) | 2,4° | 372 m / 595 m | 195 m |

EKF ZUPT chạy lại trên cùng dữ liệu đứng yên **không cải thiện** (cùng thông tin, chỉ thêm tuyến tính hoá) ⇒
dùng thẳng nghiệm MAP + `fusion_P0()` khi bắt đầu chạy. Bộ khởi tạo đề xuất đạt mức tương đương khởi tạo "biết đáp án"
mà repo đang dùng trong các ví dụ.

## 5. Khuyến nghị cấu hình

1. **Trục xoay: Z (thẳng đứng).** X/Y cho hướng mơ hồ trừ khi có magnetometer.
2. **Quay liên tục, chu kỳ ≪ thời gian tương quan bias** (≥ 18–36°/s với τ = 100 s); 6°/s bị rò bias Gauss–Markov.
   Luân phiên ±360° cho kết quả tương đương và khử thêm sai số hệ số tỉ lệ (chưa mô hình hoá trong mô phỏng).
3. **Cửa sổ căn chỉnh là số nguyên vòng, T ≥ 300 s** (industrial); thời gian cần cho σ mục tiêu:
   T = (ARW / (Ω cos φ · σ_ψ))².
4. Vị trí chỉ cần biết cỡ km cho hướng, cỡ m cho bias accel trục z (qua |g|).
5. Magnetometer chỉ nên dùng làm phụ trợ: trong mô phỏng từ trường lý tưởng nên cho hướng ~0,01°, thực tế bị
   giới hạn bởi dị thường từ (≈ 1° ⇒ sai số hướng ≈ 1°).

## Giới hạn mô phỏng

Chưa mô hình sai số hệ số tỉ lệ/lệch trục gyro, rung động khi đứng yên, lệch tâm bàn xoay (lever arm) và độ
lệch dây dọi/dị thường trọng lực; các yếu tố này sẽ làm kết quả thực tế kém hơn cận ở trên.
