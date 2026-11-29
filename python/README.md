# pynavego

Bộ công cụ Python để **mô phỏng cảm biến quán tính (IMU)** và **định vị quán tính kết hợp thông tin độ cao** từ phong vũ kế (barometer), có thêm GNSS tùy chọn. Dự án học theo cấu trúc và mô hình toán của toolbox MATLAB NaveGo ở thư mục cha (Groves 2013; Titterton & Weston 2004).

## Cài đặt và chạy

```bash
cd python
pip install -e ".[plot,test]"
python examples/example_ins_baro.py          # bảng RMSE + ins_baro_results.png
python examples/example_ins_baro.py --imu consumer
python examples/example_allan.py
pytest -q
```

## Thành phần

| Module | Nội dung | Tương ứng NaveGo |
|---|---|---|
| `earth.py` | Mô hình WGS-84: bán kính cong, trọng lực, tốc độ quay Trái Đất, transport rate | `ins/` |
| `attitude.py` | Euler ↔ DCM, Rodrigues, log ma trận quay | `conversions/` |
| `ins.py` | Cơ học strapdown trong hệ NED | `ins/*_update.m` |
| `sim/trajectory.py` | Bộ sinh quỹ đạo tham chiếu (đứng yên → chạy, rẽ, lên/xuống dốc) | *(NaveGo không có)* |
| `sim/imu.py` | IMU lý tưởng từ quỹ đạo, thêm lỗi: bias tĩnh, bias động Gauss-Markov, ARW/VRW; preset `tactical`/`industrial`/`consumer` | `simulation/`, `imu_si_errors.m` |
| `sim/baro.py` | Phong vũ kế: độ cao thật + bias + trôi Gauss-Markov + nhiễu trắng | *(mới; nằm trong roadmap của NaveGo)* |
| `sim/mag.py` | Từ kế 3 trục: từ trường Trái Đất (F, độ từ khuynh, độ từ thiên) + bias hard-iron + nhiễu | `ins_gnss_mag.m` |
| `sim/gnss.py` | GNSS vị trí/vận tốc, có khoảng mất tín hiệu | `gnss_gen.m`, `gnss_outage.m` |
| `fusion.py` | EKF trạng thái lỗi 19 trạng thái, vòng kín (baro, từ kế, GNSS) | `ins-gnss/ins_gnss.m` |
| `metrics.py`, `allan.py` | Sai số/RMSE, độ lệch Allan | `performance-analysis/`, `allan-variance/` |

## Mô hình lọc

Vector trạng thái lỗi gồm: lỗi tư thế (3), lỗi vận tốc NED (3), lỗi vị trí NED tính bằng mét (3), bias con quay (3), bias gia tốc kế (3) và **bias phong vũ kế (1)**. Bộ lọc lan truyền ở tần số IMU và cập nhật khi có mẫu baro hoặc GNSS. Sau mỗi lần cập nhật, các hiệu chỉnh được đưa ngược vào INS rồi trạng thái lỗi được đặt lại về 0.

- Kênh đứng của INS thuần túy không ổn định (δv̇_D = 2g/R·δp_D), nên sai số độ cao tăng theo hàm mũ.
- Phép đo baro `z = h_INS − (h_baro − b̂) = −δp_D − δb` giữ cho sai số độ cao bị chặn.
- Khi chỉ có baro, bias của baro không quan sát được: độ cao bám theo baro nhưng vẫn lệch đúng bằng bias đó. Khi có GNSS, bộ lọc ước lượng được bias này, nên trong lúc GNSS mất tín hiệu baro vẫn giữ độ cao chính xác.

Kết quả mẫu với IMU `industrial`, 600 s, GNSS mất tín hiệu từ 300 đến 420 s:

```
scenario           h RMSE  h RMSE out   hor RMSE  hor RMSE out
INS               3992.85     3237.11   12332.95       8784.11
INS+Baro             1.63        2.10    1451.98       1574.64
INS+GNSS             1.96        3.88      11.23         24.81
INS+GNSS+Baro        0.74        0.60      10.41         22.91
```

Đơn vị là SI, góc tính bằng radian, hệ dẫn đường NED, và `C_nb` là ma trận quay từ hệ thân sang hệ dẫn đường. Chưa mô hình hóa cánh tay đòn (lever arm) của anten GNSS.

Giấy phép: LGPL v3, giống NaveGo.

## IMU quay quanh trục X / Y / Z + encoder (rotation modulation)

`sim/rotation.py` mô phỏng IMU gắn trên bàn xoay, với trục quay trùng trục X, Y hoặc Z của xe. Có hai chế độ quay: quay liên tục, hoặc quay đảo chiều ±360° (`--mode alternate`). Encoder đo góc quay θ (lượng tử hóa 16 bit, có nhiễu). INS/EKF ước lượng tư thế của khung cảm biến `C_ns`, sau đó góc roll/pitch/yaw của xe được tính bằng `C_nb = C_ns · R_trục(θ_enc)ᵀ`.

```bash
python examples/example_rotating_imu.py                 # quay quanh X, Y, Z + IMU cố định; GNSS mất từ 60 s
python examples/example_rotating_imu.py --axes z --imu consumer --rate 60 --mode alternate
```

Kết quả mẫu (IMU `industrial`, 600 s, chỉ có GNSS trong 60 s đầu; các thống kê tính trong lúc mất GNSS):

| IMU | Hỗ trợ | Trôi ngang cuối (m) | Trôi ngang max (m) | RMSE ngang (m) | Tốc độ trôi ngang (m/phút) | Sai số độ cao cuối (m) | RMSE độ cao (m) | RMSE Roll/Pitch/Yaw (°) |
|---|---|---|---|---|---|---|---|---|
| Quay X | Chỉ IMU | 7082.6 | 7082.6 | 2815.0 | 787.0 | 80.67 | 27.21 | 0.409 / 0.178 / 0.219 |
| Quay X | IMU + Baro | 417.4 | 684.7 | 303.4 | 46.4 | 0.23 | 0.56 | 0.130 / 0.094 / 0.242 |
| Quay Y | Chỉ IMU | 9641.4 | 9641.4 | 3862.9 | 1071.3 | -201.18 | 73.43 | 0.278 / 0.528 / 0.262 |
| Quay Y | IMU + Baro | 737.0 | 820.7 | 346.7 | 81.9 | 0.15 | 0.55 | 0.155 / 0.143 / 0.352 |
| Quay Z | Chỉ IMU | 2371.8 | 2371.8 | 1039.4 | 263.5 | 124.27 | 64.20 | 0.074 / 0.075 / 0.712 |
| Quay Z | IMU + Baro | 1614.8 | 1615.7 | 747.8 | 179.4 | 0.45 | 0.63 | 0.052 / 0.070 / 0.686 |
| Cố định | Chỉ IMU | 14213.3 | 14213.3 | 5649.6 | 1579.3 | 567.27 | 257.05 | 0.845 / 0.541 / 0.934 |
| Cố định | IMU + Baro | 2872.4 | 2876.8 | 1314.2 | 319.2 | 0.47 | 0.64 | 0.272 / 0.237 / 0.957 |

### Thay baro bằng từ kế (mặc định của `example_rotating_imu.py`)

Từ kế gắn cùng IMU nên quay theo IMU. Bộ lọc dùng cả vector từ trường: `z = C_nsᵀ m_n + b̂_m − m_đo = −Cᵀ[m_n×]φ − δb_m`, kèm 3 trạng thái bias hard-iron. Nhờ vậy sai số hướng (yaw) bị chặn, nhưng độ cao thì không được hỗ trợ. Chọn nguồn hỗ trợ bằng `--aid mag|baro|both`.

| IMU | Hỗ trợ | Trôi ngang cuối (m) | Trôi ngang max (m) | RMSE ngang (m) | Tốc độ trôi ngang (m/phút) | Sai số độ cao cuối (m) | RMSE độ cao (m) | RMSE Roll/Pitch/Yaw (°) |
|---|---|---|---|---|---|---|---|---|
| Quay X | Chỉ IMU | 7082.6 | 7082.6 | 2815.0 | 787.0 | 80.67 | 27.21 | 0.409 / 0.178 / 0.219 |
| Quay X | IMU + Từ kế | 424.2 | 424.4 | 241.9 | 47.1 | 4.13 | 1.20 | 0.045 / 0.036 / 0.029 |
| Quay Y | Chỉ IMU | 9641.4 | 9641.4 | 3862.9 | 1071.3 | -201.18 | 73.43 | 0.278 / 0.528 / 0.262 |
| Quay Y | IMU + Từ kế | 303.0 | 303.0 | 122.6 | 33.7 | -13.37 | 5.74 | 0.041 / 0.038 / 0.033 |
| Quay Z | Chỉ IMU | 2371.8 | 2371.8 | 1039.4 | 263.5 | 124.27 | 64.20 | 0.074 / 0.075 / 0.712 |
| Quay Z | IMU + Từ kế | 2215.2 | 2215.2 | 952.2 | 246.1 | 126.46 | 64.99 | 0.080 / 0.064 / 0.072 |
| Cố định | Chỉ IMU | 14213.3 | 14213.3 | 5649.6 | 1579.3 | 567.27 | 257.05 | 0.845 / 0.541 / 0.934 |
| Cố định | IMU + Từ kế | 2769.2 | 2791.3 | 1344.2 | 307.7 | 313.21 | 137.56 | 0.161 / 0.103 / 0.110 |

> Các bảng ở trên là một lần chạy với phiên bản bộ sinh số ngẫu nhiên cũ. Kết quả Monte Carlo cập nhật, lý thuyết và hình ảnh nằm trong tài liệu học tập `docs/index.html` (dựng bằng `docs/make_figures.py`, `docs/monte_carlo.py`, `docs/build_doc.py`).

## Cảm biến khoảng cách LOS tới điểm xuất phát (thay baro và từ kế)

`sim/los.py` mô phỏng khoảng cách thẳng (slant range) từ điểm đầu quỹ đạo tới xe: r = |p − p0| + nhiễu (σ = 0,5 m, 10 Hz). EKF dùng phép đo `z = r_INS − r_đo = uᵀ·δp`, trong đó u là vector đơn vị hướng LOS. Một điểm neo chỉ quan sát được thành phần sai số **dọc LOS**; thành phần vuông góc vẫn trôi.

```bash
python examples/example_los_range.py --mc 12
```

Kết quả Monte Carlo 12 lần (trung vị; IMU industrial; GNSS chỉ có trong 60 s đầu; thống kê trong lúc mất GNSS):

| IMU | Hỗ trợ | RMSE ngang (m) | Ngang max (m) | Trôi cuối (m) | RMSE dọc LOS (m) | RMSE vuông góc LOS (m) | RMSE khoảng cách (m) | RMSE độ cao (m) | Nghiêng (°) | Yaw (°) | p10–p90 ngang (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Quay X | Chỉ IMU | 1232 | 3266 | 3266 | 216.5 | 1148 | 592.16 | 22.2 | 0.297 | 0.190 | 783–4673 |
| Quay X | IMU + LOS | 41 | 111 | 56 | 0.3 | 41 | 0.11 | 6.8 | 0.157 | 0.159 | 26–56 |
| Quay Y | Chỉ IMU | 4561 | 11874 | 11874 | 4555.0 | 240 | 2577.36 | 52.7 | 0.752 | 0.182 | 1735–8003 |
| Quay Y | IMU + LOS | 107 | 230 | 214 | 1.2 | 107 | 0.11 | 7.3 | 0.065 | 0.491 | 39–300 |
| Quay Z | Chỉ IMU | 710 | 1621 | 1621 | 482.4 | 472 | 496.66 | 71.6 | 0.111 | 0.941 | 545–1262 |
| Quay Z | IMU + LOS | 62 | 141 | 104 | 1.4 | 62 | 0.10 | 61.4 | 0.049 | 0.455 | 28–107 |
| Cố định | Chỉ IMU | 5027 | 13206 | 13206 | 1559.7 | 513 | 1817.75 | 225.8 | 0.822 | 1.039 | 628–8386 |
| Cố định | IMU + LOS | 200 | 395 | 289 | 7.2 | 200 | 0.12 | 169.6 | 0.183 | 1.358 | 47–383 |

![LOS](docs/figures/f12_los.png)

## Bộ định vị cấp navigation-grade, mục tiêu 1 NM sau 24 h (`pynavego.navgrade`)

Package này mô phỏng đầy đủ một INS hàng hải với IMU quay điều chế hai trục (RINS). Truth được sinh chính xác bằng cầu phương Gauss–Legendre của chuyển động tàu giải tích (sóng biển, đổi hướng) trên Trái Đất WGS-84, có nhiễu loạn trọng trường (độ lệch dây dọi, dị thường). IMU có sai số đầy đủ: bias khởi động/bất ổn định/RRW/nhiệt, ARW/VRW, hệ số tỷ lệ, lệch trục, độ nhạy g, K2, lượng tử hóa, size effect. Strapdown hai tốc độ bậc cao kết hợp với bộ lọc Kalman sai số 31 trạng thái (kể cả hệ số tỷ lệ/lệch trục gyro và nhiễu loạn trọng trường), cùng công cụ phân tích ngân sách sai số.

```bash
python examples/example_navgrade_24h.py --imu nav_marine     # căn chỉnh 4 h có GNSS, rồi 24 h không GNSS
pytest -q tests/test_navgrade.py
```

Lý thuyết, kiểm chứng, ngân sách sai số và kết quả Monte Carlo: [`docs/navgrade.md`](docs/navgrade.md). Tài liệu nhập môn dễ hiểu (trang web có minh họa tương tác và bài tập): [`docs/navgrade_hoc.html`](docs/navgrade_hoc.html).
