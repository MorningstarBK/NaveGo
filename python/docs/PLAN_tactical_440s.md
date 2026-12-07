# Kế hoạch: mô phỏng IMU tactical – INS với quỹ đạo ~440 s, GNSS mất sau 40 s

Nhánh: `claude/tactical-imu-horizontal-440s`. Nền tảng: gói `python/pynavego` (đã có

**Trạng thái: đã triển khai** (xe mặt đất, GNSS mất vĩnh viễn sau 40 s, không baro/mag/ZUPT, chỉ Python): `sim/trajectory.py:generate_ground_trajectory`, `examples/example_tactical_outage.py`, `tests/test_tactical_scenario.py`.
`generate_trajectory`, `simulate_imu(preset="tactical")`, `simulate_gnss(outages=...)`, `run_fusion`, `nav_errors`).

## 1. Mục tiêu
- Quỹ đạo 440 s, chủ yếu chuyển động ngang (độ cao biến thiên nhỏ, ±1–2 m).
- IMU cấp tactical (ARW 0.15 °/√h, VRW 0.05 m/s/√h, bias gyro 1 °/h ~ 0.5 °/h dynamic, bias accel 1 mg).
- GNSS có trong 0–40 s (để hội tụ bias/căn chỉnh), mất hoàn toàn từ t = 40 s đến hết 440 s (400 s INS thuần).
- Đánh giá độ trôi INS sau mất GNSS và so sánh với INS-only (không GNSS).

## 2. Thiết kế quỹ đạo (`sim/trajectory.py`)
Hiện `generate_trajectory` có `climb_amp=3.0` và tốc độ dao động 15±5 m/s, đứng yên 10 s. Việc cần làm:
1. Thêm tham số `climb_amp` (đã có) -> dùng `climb_amp=0.3` hoặc 0; thêm tuỳ chọn `alt_wobble` nhỏ để vẫn kích hoạt kênh dọc.
2. Thêm profile ngang động học hơn để quan sát được sai số tactical: ví dụ chuỗi đoạn thẳng + rẽ
   (tốc độ ~10–15 m/s, tốc độ góc yaw tới ~0.1 rad/s, gia tốc dọc nhẹ) thay vì chỉ sin chậm.
   Đề xuất: hàm mới `generate_horizontal_trajectory(duration=440, ...)` nhận danh sách đoạn
   `[(t_end, speed, yaw_rate), ...]`, nội suy bằng smoothstep; tái dùng công thức tích phân vị trí
   đúng như `ins_step` (bắt buộc để test "perfect IMU" vẫn đúng).
3. Giai đoạn đầu 0–10 s đứng yên (căn chỉnh), 10–40 s bắt đầu chạy trong khi GNSS còn, sau đó
   động học đa dạng (rẽ trái/phải, tăng/giảm tốc) trong khoảng 40–440 s để bias gyro/accel còn quan sát được lúc GNSS còn nhưng gây trôi khi mất.

## 3. Mô phỏng cảm biến
- IMU: `simulate_imu(ref, "tactical", seed=...)`; tần số 100 Hz.
- GNSS: `simulate_gnss(ref, outages=[(40.0, 440.0)])` (1 Hz, 2.5/2.5/5 m, 0.1 m/s). Cũng cho phép biến thể `--outage-start`.
- Không dùng baro/mag ở kịch bản chính; tuỳ chọn bật baro để chứng minh kênh độ cao.

## 4. Script: `python/examples/example_tactical_outage.py`
Tham số CLI: `--duration 440 --outage-start 40 --seed N --no-plot`.
Các kịch bản chạy bằng `run_fusion`:
| # | Kịch bản | Mục đích |
|---|----------|----------|
| A | INS-only (không GNSS) | cận trên sai số |
| B | INS/GNSS với outage từ 40 s | kịch bản chính |
| C | INS/GNSS không outage | cận dưới (tham chiếu) |
| D | (tuỳ chọn) B + baro | giữ độ cao trong outage |

Đầu ra: RMSE/CEP/sai số cuối theo (ngang, độ cao, vận tốc, attitude) tách theo `t<40` và `t>=40`;
hình `tactical_outage.png` (quỹ đạo ngang, sai số ngang theo thời gian, sai số độ cao, ước lượng bias).

## 5. Kiểm chứng / tiêu chí chấp nhận
- Perfect-IMU test: INS bám quỹ đạo tham chiếu (sai số ~ số học) với quỹ đạo ngang mới.
- Sau 400 s mất GNSS với tactical IMU: sai số ngang cỡ vài trăm mét trở xuống (ước lượng kỳ vọng: bias accel 1 mg
  gây ~ ½·0.01·400² ≈ 780 m nếu không hiệu chuẩn; sau 40 s hiệu chuẩn một phần -> thấp hơn); kịch bản B phải tốt hơn A rõ rệt.
- Độ cao: |Δh| trôi nhưng không nổ trong INS-only ngắn hạn; kênh dọc không ổn định sẽ thấy rõ -> ghi nhận trong báo cáo.
- Chạy nhiều seed (Monte Carlo ~20 lần, tái dùng `docs/monte_carlo.py`) để lấy thống kê, không dựa vào 1 seed.
- Thêm test `tests/test_tactical_scenario.py`: độ dài quỹ đạo, biên độ độ cao nhỏ, GNSS không có mẫu nào sau 40 s, B < A về RMSE ngang.

## 6. Các bước thực hiện
1. Thêm trajectory ngang (mục 2) + test perfect-IMU.
2. Viết `example_tactical_outage.py` (mục 4).
3. Thêm test (mục 5), chạy `cd python && pytest -q`.
4. Chạy Monte Carlo, ghi kết quả vào `docs/` và cập nhật `python/README.md` / `CLAUDE.md`.
5. (Tuỳ chọn) Bản MATLAB/Octave tương ứng trong `examples/` nếu cần.

## 7. Câu hỏi mở
- Quỹ đạo là phương tiện mặt đất/máy bay/tàu (quyết định tốc độ, gia tốc, rẽ)? Mặc định: xe/UGV 10–15 m/s.
- "Mất GNSS sau 40 s" là mất vĩnh viễn đến cuối 440 s (mặc định) hay chỉ một khoảng?
- Có cần ZUPT/baro/mag để hỗ trợ trong outage không (mặc định: không)?

## 8. Cập nhật (phạm vi mới): chỉ INS thuần, so sánh cấp gyro theo trục
Bỏ kịch bản GNSS/outage (`example_tactical_outage.py` đã xoá). Thay bằng `examples/example_gyro_grade_ins.py`:
INS thuần 440 s từ t = 0 với 4 cấu hình IMU – T (tactical), Z (gyro Z cấp navigation), XY (gyro X,Y cấp navigation),
XYZ (tham chiếu) – dưới 3 điều kiện (có/không sai số attitude ban đầu; accel thật/lý tưởng).
`simulate_imu(..., gyro_axes={axis: preset}, accel_scale=...)` dùng chung số ngẫu nhiên giữa các cấu hình để so sánh công bằng.
Preset `navigation`: ARW 0.002 °/√h, bias gyro 0.01 °/h (tĩnh) + 0.005 °/h (động).
