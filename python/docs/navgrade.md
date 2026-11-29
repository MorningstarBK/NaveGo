# Bộ định vị quán tính cấp navigation-grade — mục tiêu 1 NM sau 24 h

Package `pynavego.navgrade` là một chuỗi mô phỏng và định vị đầy đủ cho INS cấp navigation-grade trên tàu biển. Chuỗi gồm: quỹ đạo thật giải tích, sinh dữ liệu IMU "thật" chính xác, mô hình sai số cảm biến đầy đủ, thuật toán strapdown bậc cao, IMU quay điều chế hai trục (RINS), và bộ lọc Kalman sai số 31 trạng thái. Kịch bản đánh giá như sau: tàu neo ở cảng và được căn chỉnh/hiệu chuẩn có GNSS, sau đó **chạy 24 h hoàn toàn không có GNSS** (chỉ có tham chiếu độ cao cho kênh đứng). Chỉ tiêu là sai số vị trí ngang < 1 hải lý (1852 m) sau 24 h.

> **Kết quả (Monte Carlo, 24 h không GNSS sau 4 h căn chỉnh có GNSS ở cảng):**
> - IMU `nav_marine` (ARW 0,0005°/√h) cộng quay điều chế hai trục: **8/8 lượt < 1 NM tại 24 h**, trung vị 518 m (0,28 NM), lớn nhất 1331 m; không lượt nào vượt 1 NM trong suốt 24 h (lớn nhất 1658 m). Bộ lọc dự báo σ DRMS = 1030 m, tức bán kính 95 % ≈ 0,96 NM: **đạt 1 NM cả theo CEP50 lẫn 95 %**.
> - IMU `nav_high` (ARW 0,0008°/√h): 8/8 lượt < 1 NM tại 24 h (trung vị 742 m), nhưng bán kính 95 % theo lọc là 1,2 NM. Như vậy **đạt theo CEP50 nhưng chưa chắc đạt ở mức 95 %**.
> - Cùng IMU đó nếu không quay hoặc chỉ quay một trục: 1–4 NM. IMU navigation chuẩn 0,01°/h: trung vị 0,66 NM nhưng có lượt tới 1,5 NM.
> - Kết luận: **chỉ tiêu 1 NM/24 h đạt được với IMU ở đỉnh dải navigation-grade, quay điều chế hai trục, căn chỉnh/hiệu chuẩn ≥ 4 h, có bù bản đồ trọng trường.** Riêng thuật toán, không có cấu hình nào đạt được nếu IMU không quay.


## 1. Vì sao không thể đạt chỉ tiêu bằng strapdown thông thường

Với INS tự do, mỗi loại sai số con quay tạo ra sai số vị trí theo một quy luật riêng:

| Nguồn | Quy luật sai số vị trí | Ví dụ, sau 24 h |
|---|---|---|
| Bias con quay ε (hằng) | dao động Schuler 84 phút, cộng dao động 24 h (Earth loop) biên độ ≈ R·ε/Ω, cộng trôi kinh độ ~R·ε·t | ε = 0,005°/h → vài km đến hơn 10 km |
| Nhiễu trắng gyro (ARW) | bước ngẫu nhiên của tư thế và hướng → σ vị trí ~ R·ARW·√t·(...) | ARW 0,0008°/√h → ~1 km |
| Bias gia tốc kế b | dao động Schuler, biên độ ≈ R·b/g (bị chặn) | 30 µg → ~190 m |
| Độ lệch dây dọi ξ | giống bias gia tốc kế **không thể điều chế** | 1,5″ → ~50 m (lớn hơn nhiều nếu cộng hưởng Schuler) |

IMU cấp navigation thông thường (0,003–0,01°/h) chạy tự do chỉ đạt khoảng **1 NM/giờ**. Để đạt 1 NM/24 h, tác động của bias con quay phải giảm 2–3 bậc. Hệ quán tính hàng hải làm điều này bằng **điều chế quay (rotation modulation)**: IMU được đặt trên bàn quay hai trục và lật định kỳ, nên bias cố định trong khung cảm biến bị đảo dấu trong khung dẫn đường và trung bình về 0. Mô phỏng ở mục 6 xác nhận điều đó: cùng một IMU, khi không quay hoặc chỉ quay một trục, sai số vượt chỉ tiêu nhiều lần.

## 2. Các hiệu ứng vật lý được mô hình hóa

### 2.1 Trái Đất (`earth.py`)

| Hiệu ứng | Mô hình |
|---|---|
| Hình học | Ellipsoid WGS-84 (a, f), bán kính cong R_M, R_N theo vĩ độ |
| Quay Trái Đất | Ω = 7,292115·10⁻⁵ rad/s; ω_ie^n = Ω[cos L, 0, −sin L] |
| Transport rate | ω_en^n = [v_E/(R_N+h), −v_N/(R_M+h), −v_E tan L/(R_N+h)] |
| Coriolis, hướng tâm | đầy đủ trong phương trình vận tốc NED: v̇ = C f + g − (2ω_ie + ω_en)×v; lực ly tâm nằm trong trọng lực g |
| Trọng lực chuẩn | Somigliana WGS-84 kèm khai triển độ cao bậc 2: g(h) = g₀[1 − 2/a·(1+f+m−2f sin²L)h + 3h²/a²], và thành phần Bắc −8,08·10⁻⁹·h·sin 2L |
| **Nhiễu loạn trọng trường** | Trường ngẫu nhiên trơn (random Fourier, hiệp phương sai Gauss) cho độ lệch dây dọi ξ, η và dị thường Δg. Gồm hai thành phần: bước sóng dài (σ 5″/25 mGal, 120 km), mô tả được bằng mô hình toàn cầu kiểu EGM2008; và bước sóng ngắn dư (σ 1,5″/8 mGal, 15 km), INS không biết |
| Bất ổn định kênh đứng | δv̇_D = −2g/R·δh (hệ số mũ dương), được giữ bằng tham chiếu độ cao |

### 2.2 Chuyển động (`ship.py`, `rotation.py`)

- Tàu neo ở cảng trong thời gian căn chỉnh, sau đó tăng tốc lên 12 kn và đổi hướng 6 lần (70°, −110°, 150°, −60°, 95°, −40°). Quãng đường 24 h khoảng 530 km.
- Sóng biển: lắc ngang (roll) 5° với chu kỳ 10 s cộng 2° với chu kỳ 13,3 s; chòng chành (pitch) 2°/7,5 s; dao động hướng 1°/15 s; nhấp nhô (heave) 1 m/9 s. Khi neo, biên độ còn 30 %.
- Mọi đại lượng và đạo hàm đều ở dạng giải tích (dùng smooth step bậc 5), nên tín hiệu IMU thật không có sai số vi phân số.
- **Bàn quay hai trục**: C_bs = R_z(θ_z)·R_x(θ_x). Mỗi bước lật 180° trong 10 s (tốc độ đỉnh 36°/s) rồi dừng 50 s. Chuỗi 8 bước `z+ x+ z− x− z− x− z+ x+` đi qua 4 hướng I, R_z(π), R_z(π)R_x(π), R_x(π), mỗi hướng hai lần, mỗi lần theo một chiều quay. Kết quả: trung bình của C_bs bằng 0, nên **cả 6 bias đều bị điều chế**; và mỗi trục quay tiến và lùi cùng một góc, nên tích (hệ số tỷ lệ, lệch trục) × tốc độ bàn quay triệt tiêu trong mỗi chu kỳ 8 phút. Có thể so sánh với chế độ quay một trục (`single`, không điều chế được bias trục z) và không quay (`none`).

### 2.3 Dữ liệu IMU "thật" (`truth.py`)

Gia số lý tưởng trên mỗi khoảng 10 ms được tính bằng **cầu phương Gauss–Legendre 3 điểm** của các tín hiệu giải tích:

```
ω_is^s = C_sb(ω_nb^b + C_bn ω_in^n) + ω_bs^s
f^n    = v̇^n − g_thật(L, λ, h) + (2ω_ie + ω_en) × v^n,   f^s = C_sn f^n
Δθ = ∫ω_is^s dt,  Δv = ∫f^s dt
```

Vị trí thật là tích phân của vận tốc giải tích, dùng cùng phép cầu phương. Bộ sinh trả thêm Δω và W = ∫ωωᵀdt, nên **size effect** của gia tốc kế đặt tại r_i được tính chính xác: ∫(ω̇×r + ω×(ω×r))dt = Δω×r + W r − tr(W) r.

### 2.4 Sai số cảm biến (`imu_model.py`)

| Con quay | Gia tốc kế |
|---|---|
| bias khởi động (ngẫu nhiên mỗi lần bật) | bias khởi động |
| bất ổn định bias (Gauss–Markov, τ = 1 h) | bất ổn định bias (Gauss–Markov) |
| rate random walk | — |
| ARW (nhiễu trắng góc) | VRW |
| hệ số tỷ lệ (ppm) | hệ số tỷ lệ |
| lệch trục / không trực giao (6 tham số) | lệch trục / không trực giao |
| độ nhạy g (ma trận 3×3, °/h/g) | phi tuyến bậc 2 K2 (µg/g²) |
| trôi nhiệt dư (khởi động 4 °C + chu kỳ ngày 3 °C) | trôi nhiệt dư |
| lượng tử hóa xung có mang dư (0,1″) | lượng tử hóa (2·10⁻⁵ m/s) |
| — | **size effect**: 3 gia tốc kế lệch tâm 25 mm, sai số hiệu chuẩn cánh tay đòn 0,3 mm |

Các preset (đơn vị datasheet):

| Preset | Bias gyro bật máy | Bất ổn định | ARW | SF gyro | Bias gia tốc kế | VRW |
|---|---|---|---|---|---|---|
| `nav` (navigation chuẩn) | 0,01°/h | 0,003°/h | 0,002°/√h | 5 ppm | 50 µg | 10 µg/√Hz |
| `nav_high` (navigation cao cấp) | 0,005°/h | 0,001°/h | 0,0008°/√h | 2 ppm | 30 µg | 5 µg/√Hz |
| `nav_marine` (đỉnh dải navigation, lớp RINS hàng hải) | 0,005°/h | 0,001°/h | **0,0005°/√h** | 2 ppm | 30 µg | 5 µg/√Hz |

### 2.5 Hiệu ứng được bỏ qua có kiểm chứng độ lớn

So với ngưỡng liên quan là ~10⁻⁴ °/h ≈ 5·10⁻¹⁰ rad/s:

| Hiệu ứng | Độ lớn | Kết luận |
|---|---|---|
| Tuế sai trục Trái Đất | 50″/năm ≈ 7,7·10⁻¹² rad/s | nhỏ hơn 60 lần |
| Chương động | ~10⁻¹² rad/s | bỏ qua |
| Thay đổi độ dài ngày (LOD) | δΩ/Ω ~ 10⁻⁸ → 10⁻¹² rad/s | bỏ qua |
| Chuyển động cực | ~0,3″ trong một năm, không đổi trong 24 h | bỏ qua |
| Tuế sai trắc địa (tương đối tính) | ~6,6″/năm ≈ 10⁻¹² rad/s | bỏ qua |
| Thủy triều Trái Đất rắn | Δg ≤ 0,3 mGal, độ lệch dây dọi ~0,02″ | nhỏ hơn 50 lần so với độ lệch dây dọi dư |
| Rung động cao tần, cánh tay đòn GNSS/IMU–tâm quay | không mô hình (giả thiết đặt tại tâm, đã bù) | xem mục 8 |

## 3. Thuật toán định vị

### 3.1 Strapdown hai tốc độ (`strapdown.py`)

**Tốc độ cao (100 Hz).** Đầu tiên bù sai số cảm biến theo ước lượng của bộ lọc (bias, hệ số tỷ lệ, lệch trục) và bù size effect bằng tốc độ góc đo được. Sau đó tích lũy chính xác chuyển động trong khung thân:

```
φ_j   = Δθ_j + 1/12·Δθ_{j−1}×Δθ_j                         (coning)
Δv'_j = Δv_j + ½Δθ_j×Δv_j + 1/12·Δθ_j×(Δθ_j×Δv_j)          (bù quay bậc 2, nghịch đảo ∫exp(−s[θ×])ds)
ΔV    = Σ_j C_acc,j−1 Δv'_j,   C_acc,j = Π exp([φ×])
```

Tích các ma trận quay con được tính đúng thứ tự bằng prefix-scan song song.

> Chú ý: nếu dùng công thức sculling bậc nhất kinh điển (υ + ½α×υ + …) khi bàn quay 36°/s, hạng bậc 2 bị bỏ sót gây sai số khoảng 6·10⁻⁴ m/s sau mỗi 0,1 s. Đó là lý do phải dùng bù quay theo từng mẫu con.

**Tốc độ dẫn đường (10 Hz).** Gồm quay khung n theo ζ = ω_in Δt, trọng lực, Coriolis và vị trí, với vòng predictor–corrector hai lần cho các đại lượng ở giữa khoảng. Bản đồ trọng trường bước sóng dài được bù khi `use_map=True`.

### 3.2 Bộ lọc Kalman sai số 31 trạng thái (`kalman.py`)

| Chỉ số | Trạng thái |
|---|---|
| 0–8 | sai số tư thế φ (NED), vận tốc, vị trí (δL, δλ, δh) |
| 9–14 | bias con quay, bias gia tốc kế (khung cảm biến) |
| 15–23 | hệ số tỷ lệ con quay (3) và không trực giao (6) |
| 24–26 | hệ số tỷ lệ gia tốc kế |
| 27 | bias tham chiếu độ cao |
| 28–30 | **nhiễu loạn trọng trường dư** (N, E, D), Gauss–Markov |

Mô hình psi-angle của Groves (14.64) được mở rộng như sau:

```
φ̇  = −[ω_in×]φ + δω_in(δv, δp) − C(b_g + G(ω)[s_g; m_g])
δv̇ = [f^n×]φ + C(b_a + diag(f^s) s_a) − 2g/R·δh·e_D − x_dg − [(2ω_ie+ω_en)×]δv + [v×](2δω_ie + δω_en)
```

Vì IMU quay nhanh, các khối C, C·G(ω), C·diag(f) được lấy **trung bình trên khoảng lan truyền** (1 s). Bộ lọc chạy vòng kín: sau mỗi lần cập nhật, hiệu chỉnh được đưa ngược vào INS.

> Bài học khi phát triển: chưa có các trạng thái trọng trường, dị thường Δg theo phương đứng (chỉ 8 mGal) đã gây **2,3 km** sai số ngang chỉ sau 1 h. Nguyên nhân là bộ lọc gán sai số gia tốc đứng cho bias/hệ số tỷ lệ gia tốc kế trong khung cảm biến, rồi IMU quay làm ước lượng sai đó chiếu sang kênh ngang. Thêm 3 trạng thái x_dg đã loại bỏ hiện tượng này (còn 48 m).

### 3.3 Hỗ trợ

- **Căn chỉnh (tàu neo):** GNSS vị trí (nhiễu trắng 0,5 m cộng Gauss–Markov 1 m/300 s) và vận tốc (0,02 m/s) ở 1 Hz. Bàn quay hoạt động ngay từ đầu, nên mọi bias, hệ số tỷ lệ và lệch trục đều quan sát được. Đây là **hiệu chuẩn trong lúc vận hành**.
- **24 h tự do:** chỉ có tham chiếu độ cao (mặt biển / phong vũ / độ sâu: nhiễu 0,3 m cộng bias Gauss–Markov 1 m/1 h) để ổn định kênh đứng. **Không có thông tin vị trí hay vận tốc ngang.**

## 4. Kiểm chứng

| Kiểm tra | Kết quả |
|---|---|
| IMU hoàn hảo, quay hai trục 36°/s cộng sóng biển, 25 h (kênh đứng bám theo giá trị thật) | sai số ngang **< 5 m**, tư thế < 0,04″, tức sai số thuật toán < 0,3 % ngân sách |
| Mô hình tuyến tính 31 trạng thái so với hiệu của hai INS phi tuyến, 300 s | khớp trong vài % (`test_error_model_matches_nonlinear_ins`) |
| Tính nhất quán của bộ lọc (bật từng nguồn sai số, 2 h tự do) | mọi sai số nằm trong 1–2σ của bộ lọc |
| Trung bình C_bs của chuỗi 8 bước | < 10⁻³ (mọi bias được điều chế) |

```bash
cd python && pytest -q tests/test_navgrade.py
```

## 5. Ngân sách sai số 24 h

Phân tích độ nhạy hiệp phương sai (`budget.py`) giữ cố định chuỗi độ lợi K của bộ lọc đầy đủ, rồi lan truyền riêng từng nguồn: P_i ← ΦP_iΦᵀ + Q_i, P_i ← (I−KH)P_i(I−KH)ᵀ + K R_i Kᵀ. Tổng các P_i đúng bằng hiệp phương sai của bộ lọc.

| Nguồn (σ ngang sau 24 h, m) | `nav_marine` 4 h | `nav_high` 4 h | `nav_high` 1 h* | `nav` 1 h* |
|---|---|---|---|---|
| hệ số tỷ lệ / lệch trục con quay | 644 | 659 | 632 | 976 |
| ARW con quay | 620 | 977 | 1465 | 3172 |
| nhiễu loạn trọng trường dư | 505 | 504 | 1089 | 1854 |
| nhiễu GNSS khi căn chỉnh | 65 | 74 | 210 | 308 |
| bias con quay (bật máy + bất ổn định + RRW + nhiệt) | 27 | 26 | 32 | 85 |
| tham chiếu độ cao | 24 | 27 | 41 | 121 |
| VRW gia tốc kế | 21 | 21 | 52 | 122 |
| bias gia tốc kế | 17 | 18 | 51 | 146 |
| tư thế ban đầu | 9 | 13 | 42 | 144 |
| hệ số tỷ lệ gia tốc kế | 5 | 7 | 19 | 37 |
| vận tốc/vị trí ban đầu | 1 | 2 | 7 | 9 |
| **tổng (DRMS)** | **1030** | **1285** | **1946** | **3825** |

\* Các cột 1 h lấy từ lần chạy phát triển, cùng phiên bản thuật toán.

![budget](figures/navgrade_budget.png)

Nhận xét:

1. **Bias con quay không còn là vấn đề** (vài chục mét): quay hai trục đã triệt tiêu chúng.
2. **ARW** là giới hạn vật lý chính. Nó tác động hai lần: qua bước ngẫu nhiên trong 24 h tự do, và qua độ chính xác hướng sau căn chỉnh (σ_ψ ≈ ARW/(Ω cos L·√T)). Vì vậy căn chỉnh 4 h tốt hơn rõ rệt so với 1 h.
3. **Trường trọng lực** là nguồn lớn thứ hai, dù đã bù bằng bản đồ bước sóng dài. Muốn giảm thêm cần bản đồ độ lệch dây dọi phân giải cao.
4. Hệ số tỷ lệ/lệch trục con quay còn dư vài trăm mét: khi tàu đổi hướng, phép triệt tiêu đối xứng không còn hoàn hảo.

## 6. Kết quả Monte Carlo (24 h không GNSS)

| Cấu hình | Số lượt | Sai số tại 24 h: trung vị / max (m) | Max trong suốt 24 h (m) | Lượt < 1 NM tại 24 h | σ DRMS bộ lọc tại 24 h (m) | Bán kính 95 % theo lọc (NM) |
|---|---|---|---|---|---|---|
| `nav_marine`, quay 2 trục, căn chỉnh 4 h | 8 | 518 / 1331 | 1658 | 8/8 | 1030 | 0.96 |
| `nav_high`, quay 2 trục, căn chỉnh 4 h | 8 | 742 / 1767 | 2546 | 8/8 | 1284 | 1.20 |
| `nav_high`, quay 2 trục, căn chỉnh 1 h | 8 | 1411 / 3677 | 4287 | 5/8 | 1946 | 1.82 |
| `nav` (chuẩn), quay 2 trục, căn chỉnh 4 h | 4 | 1217 / 2742 | 4148 | 3/4 | 2820 | 2.64 |
| `nav_high`, quay 1 trục, căn chỉnh 4 h | 4 | 3796 / 8067 | 8067 | 1/4 | 8206 | 7.67 |
| `nav_high`, không quay, căn chỉnh 4 h | 4 | 2464 / 7428 | 7513 | 1/4 | 7930 | 7.41 |

Bán kính 95 % theo lọc = 1,73·σ_DRMS (phân bố tròn). Số lượt Monte Carlo còn ít (4–8), nên các con số max/95 % thực nghiệm chỉ mang tính định hướng; σ của bộ lọc (đã kiểm chứng nhất quán) là ước lượng ổn định hơn.

![mc](figures/navgrade_mc.png)

## 7. Cách chạy

```bash
cd python
python examples/example_navgrade_24h.py --imu nav_marine            # ~5 phút, vẽ navgrade_nav_marine_dual.png
python examples/example_navgrade_24h.py --imu nav_high --scheme none # so sánh: không quay
python docs/navgrade_montecarlo.py --cases nav_marine:dual:4:8 nav_high:dual:4:8
python docs/navgrade_budget.py --imu nav_marine --align 4
python docs/navgrade_figures.py
```

API:

```python
from pynavego.navgrade import NavConfig, GravityConfig, run
r = run(NavConfig(imu="nav_marine", scheme="dual", t_align=4*3600, t_free=24*3600, seed=1))
print(r.summary())          # final_m, final_nmi, max_free_m, final_sigma_m
```

Có thể bật/tắt từng nguồn sai số bằng `NavConfig(imu_enable=dict(size=False, k2=False, ...))` và `GravityConfig(enabled=..., use_map=...)`. Thời gian chạy khoảng 4–5 phút cho 28 h mô phỏng (IMU 100 Hz) trên một lõi.

## 8. Giới hạn và hướng mở rộng

- Đây là **mô phỏng**: kết quả phụ thuộc vào thông số cảm biến và môi trường giả định (đặc biệt là ARW và độ lệch dây dọi dư). Với IMU thật, cần nhận dạng thông số bằng Allan variance (`pynavego.allan`) và hiệu chuẩn nhiều vị trí.
- Chưa mô hình: cánh tay đòn anten GNSS và cánh tay đòn từ tâm bàn quay đến IMU (giả thiết đã bù), rung cao tần, sai số encoder (encoder chỉ dùng để xuất tư thế tàu, không ảnh hưởng định vị), độ đàn hồi của thân tàu.
- Tốc độ kế (EM-log) đo vận tốc so với nước. Dòng chảy 0,5 m/s gây trôi khoảng 40 km/24 h, nên log chỉ dùng để giảm chấn Schuler chứ không bảo đảm vị trí; DVL bám đáy chỉ dùng được ở vùng nước nông. Vì vậy chỉ tiêu ở đây được đánh giá ở chế độ **quán tính tự do**, là trường hợp khó nhất.
- Muốn còn tốt hơn: dùng ARW thấp hơn (FOG/RLG lớp chiến lược), bản đồ trọng trường phân giải cao, căn chỉnh dài hơn, hoặc đặt lại vị trí định kỳ bằng các nguồn khác (đối sánh địa hình/trọng lực, thiên văn).
