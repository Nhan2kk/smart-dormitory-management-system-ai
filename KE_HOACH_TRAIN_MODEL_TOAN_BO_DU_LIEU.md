# Model AI phát hiện bất thường điện nước: hoạt động thế nào?

> Cập nhật 05/10/2026. Tài liệu giải thích **model làm gì, train ra sao, đo độ tin cậy thế nào** cho
> phần AI phát hiện bất thường. Ai đọc xong cũng chạy lại được và hiểu được các con số trong báo cáo.
> Phần hỏi đáp nội quy (RAG) xem [README.md](README.md).

---

## 1. Tóm tắt trong 1 phút

- Mỗi giờ, IoT service gửi số đo điện nước của một phòng sang AI. AI trả về **điểm rủi ro 0–1** và
  **lý do bằng tiếng Việt**. Từ **0,70** trở lên là **bất thường**.
- Điểm rủi ro đến từ hai phần cộng lại:
  1. **Model học máy** (2 Isolation Forest, một cho điện, một cho nước). Model chỉ học
     **"thế nào là bình thường"**, rồi cảnh báo những giờ khác xa bình thường.
  2. **Luật nghiệp vụ** (sụt áp, nước chảy lúc 1–5h sáng, vượt mức cao nhất từng thấy...).
- Model được train trên **toàn bộ giờ bình thường** của 3 nguồn: dữ liệu sinh mô phỏng, simulator
  của IoT trong MongoDB và thiết bị thật (A101). Giờ có sự cố bị loại khỏi tập train.
- Trước khi dùng một model mới, hệ thống **đo độ tin cậy** (precision, recall, F1, báo nhầm...) và
  chỉ thay model khi model mới **đạt cổng chất lượng** và **không kém model đang chạy**.

```text
IoT (mỗi giờ) ──► POST /anomaly/predict ──► đặc trưng ──► Isolation Forest điện/nước ──► điểm 0..1
                                                        └► luật nghiệp vụ ───────────────┘
                                                                      │
                                     điểm ≥ 0,70 ⇒ bất thường + lý do ◄┘
```

---

## 2. Khi chạy: một giờ dữ liệu được chấm như thế nào

**Đầu vào** (IoT gửi): số đo của giờ vừa qua (kWh, công suất, điện áp, dòng; lít nước, lưu lượng,
số phút có nước chảy), **168 giờ lịch sử** của cùng thiết bị và **số sinh viên đang ở**.

**Bước 1. Dựng đặc trưng** (`feature_builder.py`): điện có 19 đặc trưng, nước có 18. Ví dụ:
- giá trị giờ này, trung bình 1h/24h/168h trước, **cùng giờ tuần trước**;
- lượng dùng **trên mỗi người** và **so với mức nền** của phòng cùng số người;
- giờ trong ngày, ngày trong tuần, cuối tuần (mã hóa sin/cos);
- nước: số giờ chảy liên tục.

**Bước 2. Isolation Forest chấm điểm.** Mỗi model trả về một số `decision_function`: càng lớn càng
bình thường. Con số này được **đổi sang rủi ro 0–1** theo phân vị của dữ liệu bình thường:

| Giờ này "lạ" cỡ nào so với dữ liệu bình thường | Rủi ro |
|---|---|
| Ở giữa (trung vị) | 0,05 |
| Lạ hơn 95% giờ bình thường | 0,20 |
| Lạ hơn 99% | 0,35 |
| Lạ hơn 99,9% | 0,55 |
| Lạ hơn **mọi** giờ bình thường đã thấy | **0,70** (ngưỡng cảnh báo) → tới 1,0 |

Nhờ cách đổi này, model chỉ cảnh báo khi một giờ lạ hơn tất cả những gì nó từng thấy là bình thường.

**Bước 3. Luật nghiệp vụ** nâng điểm lên khi có dấu hiệu rõ ràng:

| Luật | Điểm tối thiểu |
|---|---|
| Điện áp thấp < 190 V | 0,75 |
| Không có điện, kể cả điện chờ (nghi công tơ đứng) | 0,75 |
| Nước chảy ≥ 15 phút, ≥ 0,2 L/phút trong 1h–5h sáng | 0,80 |
| Vượt 1,15 × mức cao nhất từng thấy của phòng cùng số người | 0,80 |
| Tổng 24h vượt "dải bình thường" đã học của phòng cùng số người | tùy mức vượt |

**Đầu ra:** `mlElectricRisk`, `mlWaterRisk`, `mlRiskScore` = max(điện, nước), `isAnomaly`
(≥ 0,70), `reasons` (lý do tiếng Việt), `modelVersion`. IoT gộp thêm luật riêng của nó rồi tạo
**sự cố** trên màn Giám sát sự cố IoT.

Nếu file model hỏng hoặc không khớp checksum, service tự chuyển sang **chế độ dự phòng**
(`isFallback=true`), chấm bằng công thức đơn giản thay vì dừng hẳn.

---

## 3. Dữ liệu dùng để train

### 3.1. Ba nguồn

| Nguồn | Là gì | Số giờ (lần chạy 05/10) |
|---|---|---|
| `SYNTHETIC` | AI tự sinh: 27 phòng (0–8 người, mỗi mức 3 phòng) × 56 ngày | 36.288 |
| `IOT_SIMULATED` | Simulator của IoT ghi vào MongoDB (`SIM_*`, firmware `simulator-2.*`) | 1.338 |
| `REAL` | Thiết bị thật ESP32 ở A101 | 65 |

Cả hai bộ mô phỏng dùng **chung một hồ sơ tiêu thụ** (`profile.py` ⇄ `RoomConsumptionProfile.java`),
nên dữ liệu mô phỏng giúp phủ đủ mọi mức số người, giờ trong ngày, cuối tuần. Dữ liệu thật quá ít để
tự train, nên được **lặp ×3** (nếu cấu hình chọn `real_weight=3`) để không bị lấn át hoàn toàn.

### 3.2. Những giờ bị loại (`telemetry_data.py`)

Model học "bình thường", nên **mọi giờ đáng ngờ đều bị loại**:

| Lý do loại | Mã trong thống kê |
|---|---|
| Không rõ nguồn (REAL nhưng thiết bị `SIM_*`, hoặc ngược lại) | `UNKNOWN_SOURCE` |
| Dữ liệu simulator v1 cũ (thiếu trường tiêu thụ) | `SIMULATOR_V1_OR_UNKNOWN` |
| Giờ đang chạy kịch bản demo (`simulationScenarioId ≠ NORMAL`) | `DEMO_SCENARIO` |
| Chưa được chấm rủi ro / cảm biến lỗi / khoảng đo thiếu | `NOT_SCORED`, `SENSOR_ERROR`, `PARTIAL_INTERVAL` |
| Thiếu số người hoặc thiếu lượng tiêu thụ | `MISSING_OCCUPANTS`, `MISSING_CONSUMPTION` |
| Điểm rủi ro ≥ 0,5, **cộng thêm 2 giờ trước và sau** | `INCIDENT_WINDOW` |
| Nhân viên đã kết luận **"Sự cố thật"** (± 2 giờ) | `CONFIRMED_INCIDENT` |
| Trùng (cùng thiết bị, cùng giờ) | `DUPLICATE_HOUR` |

Riêng các khung giờ nhân viên kết luận **"Báo nhầm"** thì được **đưa lại vào train** như giờ bình
thường, để model học từ chính lỗi của nó.

MongoDB **chỉ được đọc** (`find`), không bao giờ ghi.

---

## 4. Train thế nào (`scripts/train_best_model.py`)

Train một lần mất khoảng 1 giờ (chế độ `--quick` khoảng 12 phút). Quy trình gồm 6 bước:

```text
[1] Gom dữ liệu ─► [2] Dò 72 cấu hình ─► [3] Top 5 × 5 seed ─► [4] Train 100% dữ liệu
                                                                    │
         [6] Lưu hồ sơ JSON (+ đóng gói nếu đạt) ◄─ [5] Đánh giá độc lập + cổng chất lượng
```

**[1] Gom dữ liệu:** 3 nguồn ở mục 3. Nếu không đọc được MongoDB thì script dừng (hoặc chạy
`--no-mongo` để chỉ dùng dữ liệu sinh).

**[2] Dò cấu hình (vòng 1).** Mỗi cấu hình được train ở chế độ **`split`**: trong mỗi chuỗi giờ,
chia theo thời gian **70% train / 10% hiệu chỉnh ngưỡng / 20% kiểm tra**. Chia theo thời gian (không
xáo trộn) để model không "nhìn thấy tương lai". Một số phòng mô phỏng (tòa C) không đưa vào train để
đo khả năng áp dụng cho **phòng mới**. Model được chấm trên phần 20% kiểm tra và một bộ **kịch bản
sự cố mô phỏng** (seed A = 7).

| Tham số | Giá trị thử | Ý nghĩa |
|---|---|---|
| `n_estimators` | 200, 400 | số cây |
| `max_samples` | auto (256), 512, 1024 | số mẫu mỗi cây |
| `max_features` | 1,0; 0,8 | tỷ lệ đặc trưng mỗi cây |
| `band_margin` | 0,20; 0,25; 0,30 | biên an toàn của "dải bình thường" |
| `real_weight` | 1, 3 | số lần lặp dữ liệu thật |

Tổng cộng 2 × 3 × 2 × 3 × 2 = **72 cấu hình**. (`contamination` không cần dò vì điểm rủi ro đã
được hiệu chỉnh theo phân vị, tham số này không làm đổi kết quả.)

**[3] Kiểm tra độ ổn định (vòng 2):** 5 cấu hình tốt nhất chạy lại với **5 seed** khác nhau
(42, 7, 13, 21, 99), mỗi seed một bộ kịch bản mới. Cấu hình thắng phải đạt cổng ở mọi seed và có độ
lệch chuẩn F1 ≤ 0,03, sau đó chọn F1 trung bình cao nhất.

**[4] Train bản dùng thật trên 100% dữ liệu** (chế độ **`full`**), gồm mọi nguồn và mọi phòng.
Vì không còn dữ liệu riêng để hiệu chỉnh ngưỡng, hệ thống dùng **đánh giá chéo theo thời gian**: chia
mỗi chuỗi thành 5 lát liên tiếp, lần lượt train trên 4 lát và chấm lát còn lại. Ngưỡng được lấy từ
điểm của những giờ model con **chưa thấy**, nên không bị lạc quan.

**[5] Đánh giá độc lập, một lần duy nhất:** 18 **phòng mới** chưa từng thấy (tòa N, thời gian sau
dữ liệu train) và bộ kịch bản **seed B = 2026** (khác seed A). Cả model mới và model đang chạy đều
được chấm trên cùng bộ này. Không được chỉnh lại sau khi đã xem kết quả. (Các tập test và file
dữ liệu: mục 5b.)

**[6] Lưu kết quả:** hồ sơ lượt train (JSON) vào `app/modules/anomaly/models/history/<id>.json`, xem
trên trang **Model AI** của web (backend chỉ trả dữ liệu, mọi giao diện nằm ở FE). Nếu đạt cổng và không dùng `--dry-run`, model
mới được copy vào `app/modules/anomaly/models/` (bản cũ được sao lưu trong
`artifacts/models_backup/`).

```bash
python scripts/train_best_model.py --quick --dry-run   # thử nhanh, không thay model
python scripts/train_best_model.py                      # chạy thật, thay model nếu đạt
```

Tùy chọn: `--quick` (4 cấu hình, 2 seed), `--dry-run` (không thay model), `--no-mongo` (chỉ dữ
liệu sinh), `--version <tên>`. `scripts/iot/train.py` chỉ là lối tắt gọi script này.

---

## 5. Đo độ tin cậy bằng gì (`metrics.py`)

Không dùng "accuracy", vì gần như mọi giờ đều bình thường: một model không bao giờ cảnh báo vẫn đạt
~99% accuracy. Thay vào đó, hệ thống đo **theo sự kiện**, giống cách người vận hành nhìn hệ thống:

| Chỉ số | Hiểu đơn giản |
|---|---|
| **Precision** | Trong các **đợt cảnh báo** (giờ cảnh báo liền nhau gộp thành một đợt), bao nhiêu % là sự cố thật |
| **Recall** | Trong các **sự cố**, bao nhiêu % được cảnh báo ít nhất một lần |
| **F1** | Cân bằng giữa precision và recall |
| **Báo nhầm/phòng/ngày** | Số giờ cảnh báo trên phòng bình thường, chia cho số phòng-ngày |
| **Độ trễ** | Bao nhiêu giờ từ lúc sự cố bắt đầu tới lần cảnh báo đầu tiên (trung vị) |
| **PR-AUC** | Chất lượng xếp hạng điểm rủi ro, không phụ thuộc ngưỡng 0,70 |
| **Độ nhạy sự cố nhẹ** | Recall trên sự cố chỉ tăng 1,6–2 lần (báo cáo riêng, không dùng làm cổng) |

Các kịch bản sự cố mô phỏng gồm: rò nước ban đêm, bồn cầu rỉ nước, vỡ ống, phòng trống có người ở,
quá tải công suất, sụt áp, công tơ đứng, và hai loại nhẹ (điện / nước tăng nhẹ). Mỗi loại có 24 sự
kiện, rải đều theo số người và giờ bắt đầu.

Tất cả chỉ số được tính cho cả **ML riêng** và **kết hợp ML + luật** (đúng như hệ thống chạy thật),
theo từng loại sự cố, số người, nguồn dữ liệu và phòng mới.

---

## 5b. Tập test: lấy ở đâu, file nằm đâu, test như thế nào

Chưa có sự cố **thật** nào được gán nhãn, nên **sự cố để test là sự cố mô phỏng** do AI tự tạo. Giờ
**bình thường** để đo báo nhầm thì lấy từ phần dữ liệu **không đưa vào train** (cả mô phỏng và thật).

### 5b.1. Bốn tập test

| Tập | Dùng ở bước | Gồm những gì | Số giờ |
|---|---|---|---|
| **Giờ bình thường giữ riêng** | Chọn cấu hình, nút Train lại | 20% **cuối** theo thời gian của mỗi chuỗi giờ (mọi nguồn, kể cả A101 thật) + toàn bộ 9 phòng **tòa C** (không bao giờ train, để đo phòng mới) | 16.938 (phần mô phỏng) |
| **Kịch bản sự cố seed A = 7** | Chọn cấu hình, nút Train lại | 9 loại × 24 sự kiện = 216 phòng giả, mỗi phòng 21 ngày | 108.864 (5.688 giờ sự cố) |
| **Phòng mới độc lập** | Đánh giá độc lập (một lần) | 18 phòng **tòa N** (2 phòng mỗi mức 0–8 người), thời gian **sau** dữ liệu train; 7 ngày đầu chỉ làm lịch sử, chấm 14 ngày sau | 9.072 (chấm 6.066) |
| **Kịch bản sự cố seed B = 2026** | Đánh giá độc lập (một lần) | Như seed A nhưng khác phòng, giờ bắt đầu, mức độ | 108.864 (5.688 giờ sự cố) |

Seed khác nhau đảm bảo model không thể "học thuộc" bộ đã dùng để chọn cấu hình.

### 5b.2. File dữ liệu test nằm ở đâu

Khi train, các tập test **được sinh lại trong bộ nhớ** từ seed cố định, nên mỗi lần chạy ra **giống
hệt nhau**. Vì sinh kịch bản mất khoảng 1 phút, bản sao đã xuất sẵn được **đi kèm repo và image** để
trang Model AI đọc. Chạy lại lệnh dưới đây khi đổi hồ sơ tiêu thụ, kịch bản hoặc seed:

```bash
python scripts/iot/export_test_data.py               # chỉ phần mô phỏng (luôn giống nhau)
python scripts/iot/export_test_data.py --with-mongo  # gộp thêm giờ bình thường từ MongoDB (chỉ đọc)
```

| File | Nội dung |
|---|---|
| `app/modules/anomaly/test_sets/normal_test_split.jsonl.gz` | Giờ bình thường giữ riêng |
| `app/modules/anomaly/test_sets/scenarios_seedA_7.jsonl.gz` | Kịch bản sự cố seed A |
| `app/modules/anomaly/test_sets/independent_normal.jsonl.gz` | 18 phòng mới; `evaluated=true` là giờ được chấm |
| `app/modules/anomaly/test_sets/scenarios_seedB_2026.jsonl.gz` | Kịch bản sự cố seed B |
| `app/modules/anomaly/test_sets/manifest.json` | Số giờ, số phòng, số sự kiện theo loại, sha256 từng file |

Mỗi file có **một dòng cho mỗi phòng** (`{"room": ..., "hours": [...]}`), mỗi giờ gồm: `room_code`, `timestamp`, `occupantsCount`, `reading` (số đo như IoT
gửi) và nhãn `is_anomaly`, `anomaly_type`, `event_id`, `severity`.

Nơi sinh ra dữ liệu trong code:

| Dữ liệu | Code |
|---|---|
| Giờ bình thường mô phỏng (tòa A, B, C) | `training/synthetic.py` → `generate_normal()` |
| Giờ bình thường MongoDB (IOT_SIMULATED, REAL) | collection `iot_hourly_telemetry` → `training/telemetry_data.py` |
| Mốc chia 70/10/20 của từng chuỗi | `training/trainer.py` → `split_room()`, lưu trong `model_manifest.json` → `dataset.splits` |
| Kịch bản sự cố | `training/synthetic.py` → `generate_evaluation_anomalies(seed)` |
| Phòng mới tòa N | `training/evaluation_sets.py` → `EvaluationSetBuilder.independent_normal()` |

Kết quả test được lưu ở:

| File | Nội dung |
|---|---|
| `app/modules/anomaly/models/history/<id>.json` | Hồ sơ đầy đủ của lượt train (mọi chỉ số chi tiết) |
| `app/modules/anomaly/models/evaluation.json` | Chỉ số của model đang đóng sẵn (có sau khi đóng gói v3) |
| `data/iot/evaluation_report.json` | Kết quả của `scripts/iot/evaluate.py` |

`data/iot/synthetic_normal.json.gz` và `synthetic_anomalies.json.gz` là file **cũ** của bản v2
(do `synthetic_generator.py` ghi). Chúng **không** còn được dùng để đánh giá.

### 5b.3. Sự cố mô phỏng được tạo thế nào

Mỗi sự cố là một phòng giả 21 ngày: **14 ngày đầu bình thường** (để có đủ 168 giờ lịch sử như thật),
sau đó chèn sự cố và **gắn nhãn từng giờ** (`is_anomaly = true`).

| Loại | Cách tạo |
|---|---|
| `NIGHT_LEAK` – rò nước ban đêm | Nước chảy 1h–5h, 2 đêm liên tiếp |
| `RUNNING_TOILET` – bồn cầu rỉ | Thêm 0,3–0,6 L/phút liên tục 72 giờ |
| `PIPE_BURST` – vỡ ống | 15–25 L/phút trong 20–60 phút |
| `UNREGISTERED_OCCUPANCY` – phòng trống có người ở | Hồ sơ 0 người nhưng có 1–2 người dùng điện nước 96 giờ |
| `OVERLOAD` – quá tải | Công suất đỉnh 2.300–3.600 W |
| `VOLTAGE_DROP` – sụt áp | Điện áp 160–188 V trong 3 giờ |
| `SENSOR_STUCK` – công tơ đứng | Mọi số đo bằng 0 trong 8 giờ |
| `MILD_ELECTRICITY` / `MILD_WATER` – sự cố nhẹ | Tăng 1,6–2 lần trong 24 giờ (chỉ báo cáo, không dùng làm cổng) |

### 5b.4. Test như thế nào (`metrics.py` → `evaluate_detailed`)

1. **Chấm từng giờ giống hệt khi chạy thật:** dựng đúng request IoT gửi (số đo + 168 giờ lịch sử +
   số người) rồi gọi service. Mỗi giờ có 2 kết quả: **ML** (điểm ≥ 0,70) và **kết hợp** (ML **hoặc**
   luật của IoT). Cổng chất lượng dùng kết quả **kết hợp**.
2. **Gán vai trò cho từng giờ:** giờ có nhãn sự cố là `anomaly`; 24 giờ ngay sau sự cố là `ignore`
   (trung bình 24h vẫn chứa sự cố nên cảnh báo lúc đó không tính là nhầm); còn lại là `normal`.
3. **Tính chỉ số theo sự kiện** (mục 5). Ví dụ một sự cố bồn cầu rỉ 72 giờ:

   ```text
   giờ:       | 1  2  3  4 ... 72 | 24h sau  | ... bình thường ...
   nhãn:      |  sự cố (1 sự kiện) | bỏ qua   |
   cảnh báo:  | ✗  ✔  ✔  ✗ ...     |          |   ✔ (1 giờ lẻ)
   ⇒ recall 1/1 · độ trễ 1 giờ · 2 đợt cảnh báo, 1 đúng ⇒ precision 50% · 1 giờ báo nhầm
   ```

4. **Chia nhỏ** theo loại sự cố, số người, nguồn dữ liệu, phòng mới.
5. **So với cổng chất lượng** (mục 6) và với model đang chạy (chấm trên cùng tập test).

Recall tính theo **sự kiện**, nên một sự cố dài chỉ cần bị báo vài giờ là đã tính bắt được. Vì vậy,
số giờ sự cố không bị báo (`fn` trong ma trận nhầm lẫn theo giờ) có thể lớn mà recall vẫn 100%.

Chấm lại model đang chạy trên bộ test độc lập (không train): `python scripts/iot/evaluate.py`.

### 5b.5. Con số này chứng minh được gì

- Model **bắt được các kiểu sự cố đã mô phỏng** và **ít báo nhầm** trên dữ liệu bình thường chưa
  từng thấy, kể cả ở phòng mới.
- Con số **chưa** phải độ chính xác ở phòng thật. Dữ liệu thật mới đo được báo nhầm, và cần ≥ 7 ngày
  giờ thật thì mới kết luận được.
- Độ chính xác trên phòng thật được đo dần bằng **kết luận của nhân viên** (mục 8).

### 5b.6. Xem trên giao diện (trang Model AI)

Mọi thông tin về train và test đều xem được ở trang **Model AI** (`/settings/anomaly-model`):

| Ở đâu trên trang | Xem được gì |
|---|---|
| Thẻ **Model đang chạy** | Phiên bản, ngày train, cách train, số giờ theo nguồn, cấu hình |
| **Độ tin cậy của model đang chạy** | Precision, recall, F1, báo nhầm, độ trễ, cổng chất lượng, theo loại sự cố, đường P–R, ma trận nhầm lẫn |
| **Độ chính xác thực tế** | Precision từ kết luận của nhân viên (7 / 30 ngày / toàn bộ) |
| **Dữ liệu test** | 4 tập test: dùng khi nào, số phòng, số giờ, số sự cố, seed, tên file, dung lượng. Nút **xem** và **tải file** |
| Nút **Mở tập test** | Chọn tập → lọc theo loại sự cố → chọn phòng → biểu đồ điểm rủi ro từng giờ (vùng đỏ là giờ sự cố, nét đứt là ngưỡng), bảng từng giờ (số đo, nhãn, điểm, bắt đúng / báo nhầm / bỏ sót, lý do), tóm tắt (bắt được không, độ trễ, số giờ báo nhầm). Điểm do **model đang chạy** chấm trực tiếp |
| **Model hoạt động thế nào** | Chấm điểm, dữ liệu train, train và chọn cấu hình, cách test, ý nghĩa chỉ số, ngưỡng cổng chất lượng. Số liệu lấy thẳng từ hằng số trong code AI |
| **Độ tin cậy** → *Báo nhầm theo nhóm* | Báo nhầm theo số người ở, theo nguồn dữ liệu, ở phòng mới so với phòng đã train |
| **Lịch sử các lượt train** → Xem chi tiết | Dữ liệu (theo nguồn, theo số người, bị loại vì sao), phản hồi nhân viên, so với model trước, cổng chất lượng, top 10 cấu hình vòng 1, độ ổn định qua nhiều seed, thư viện |

API tương ứng (AI service, server chuyển tiếp qua `/management/ai/anomaly-models/...`):
`/models/test-sets`, `/models/test-sets/series`, `/models/test-sets/download`, `/models/methodology`,
`/models/jobs`, `/models/jobs/details`. Tất cả trả JSON (hoặc file dữ liệu); giao diện chỉ nằm ở FE.

---

## 6. Cổng chất lượng: khi nào được thay model (`jobs.py`)

Model mới chỉ được dùng khi đạt **tất cả** điều kiện:

| Mã | Điều kiện | Ngưỡng |
|---|---|---|
| `FALSE_ALERTS` | Báo nhầm trên phòng bình thường | ≤ 0,05 lần/phòng/ngày (~1 lần/20 ngày) |
| `PRECISION` | Precision kết hợp | ≥ 90% |
| `KIND_RECALL` | Recall **từng loại** sự cố (trừ loại nhẹ) | ≥ 95% |
| `DETECTION_DELAY` | Trung vị độ trễ phát hiện | ≤ 2 giờ |
| `NEW_ROOM_FALSE_ALERTS` | Báo nhầm ở phòng chưa từng train | ≤ 0,08 lần/phòng/ngày |
| `REAL_FALSE_ALERTS` | Báo nhầm trên dữ liệu thật (chỉ xét khi có **≥ 7 ngày** giờ thật để chấm) | ≤ 0,10 lần/ngày |
| `F1_NOT_WORSE` | F1 không kém model đang chạy | dung sai 0,01 |
| `KIND_RECALL_NOT_WORSE` | Recall từng loại không kém model đang chạy | dung sai 0,01 |

Vì sao `REAL_FALSE_ALERTS` cần ≥ 7 ngày: hiện chỉ có khoảng 13 giờ thật để kiểm tra. Khi đó, chỉ
**1 lần** báo nhầm đã thành ~1,85 lần/ngày và sẽ chặn mọi lần train lại, còn 0 lần thì cũng chưa
chứng minh được gì. Khi chưa đủ dữ liệu, con số vẫn được ghi trong hồ sơ (`realFalseAlertsPerDay`,
`realEvaluatedHours`) nhưng không dùng để chặn.

---

## 7. Nút "Train lại" trên giao diện

Trang **Model AI** (`/settings/anomaly-model`, xem cần quyền `IOT_READ`) có nút **Train lại**.
Server gọi `POST /anomaly/models/retrain`, gửi kèm các kết luận "Báo nhầm"/"Sự cố thật" của nhân
viên. AI chạy job nền theo các bước:

1. **Đọc dữ liệu:** dữ liệu sinh + MongoDB. **Nếu MongoDB lỗi thì job dừng (`FAILED`)** và giữ model
   cũ. Lý do: train tiếp chỉ với dữ liệu sinh sẽ ra một model mất dữ liệu thật mà vẫn dễ qua cổng.
2. **Train ứng viên** ở chế độ `split` với **cấu hình đã chốt** của model đang chạy (không dò lại
   72 cấu hình).
3. **Chấm** cả ứng viên và model đang chạy trên cùng giờ kiểm tra và cùng bộ kịch bản, rồi qua
   **cổng chất lượng** (mục 6). Không đạt thì `REJECTED`, giữ model cũ.
4. Đạt thì **train lại trên 100% dữ liệu** (chế độ `full`), lưu phiên bản vào
   `ANOMALY_MODEL_STORE_DIR`, áp dụng ngay (`ACTIVATED`) và giữ 5 phiên bản gần nhất.

Mọi lượt train (kể cả bị từ chối hay lỗi) đều được lưu hồ sơ: dữ liệu theo nguồn, cấu hình, chỉ số,
kết quả từng tiêu chí, người chạy và thời gian. Hồ sơ xem được ở bảng **Lịch sử train**.

Khi service khởi động, nó nạp phiên bản đã áp dụng trong kho model. Nếu chưa có phiên bản nào, nó
dùng model đóng sẵn trong image.

---

## 8. Phản hồi của nhân viên

- Khi đóng sự cố trên màn **Giám sát sự cố IoT**, nhân viên chọn kết luận: **Sự cố thật**, **Báo
  nhầm** hoặc **Không xác định** (server lưu vào `iot_incidents.verdict`).
- Trang **Model AI** hiển thị **precision thực tế** = sự cố thật / (sự cố thật + báo nhầm), theo
  phiên bản model. Dưới 20 kết luận thì ghi "chưa đủ dữ liệu".
- Lần train lại sau: giờ "Báo nhầm" được học lại như giờ bình thường, giờ "Sự cố thật" bị loại.

Đây là cách duy nhất để đo độ chính xác trên **phòng thật** theo thời gian.

---

## 9. Trạng thái hiện tại

| Hạng mục | Trạng thái |
|---|---|
| Loader 3 nguồn, bộ lọc, phản hồi nhân viên | ✔ xong |
| Trainer 2 chế độ (`split`/`full`), cấu hình tham số hóa | ✔ xong |
| Chỉ số theo sự kiện, kịch bản mở rộng + sự cố nhẹ | ✔ xong |
| Script `train_best_model.py` + hồ sơ lịch sử (xem trên trang Model AI) | ✔ xong, mới chạy thử `--quick --dry-run` |
| Nút Train lại, cổng chất lượng, lịch sử train, API | ✔ xong |
| Trang Model AI, kết luận khi đóng sự cố (FE + server) | ✔ xong |
| **Chạy bản đầy đủ để đóng gói model v3** | ☐ chưa: model đang chạy vẫn là `v2.0.0-iforest` |

Kết quả lần chạy thử (05/10, `--quick --dry-run`, đánh giá độc lập):

| | Model mới | `v2.0.0-iforest` |
|---|---|---|
| Precision | 0,9915 | 0,9664 |
| Recall | 1,00 | 1,00 |
| F1 | 0,9957 | 0,9829 |
| Báo nhầm/phòng/ngày | 0,0012 | 0,0064 |
| PR-AUC | 0,889 | 0,840 |
| Bắt sự cố nhẹ | 0,42 | 0,46 |

**Việc tiếp theo:** chạy `python scripts/train_best_model.py` (bản đầy đủ, có MongoDB) để đóng gói
model `v3.0.0-iforest-alldata-<ngày>`, rồi build lại image AI.

### Sửa ngày 05/10/2026

- Tiêu chí báo nhầm trên dữ liệu thật chỉ áp dụng khi có ≥ 7 ngày giờ thật (trước đây chỉ ~13 giờ
  dữ liệu đã có thể chặn mọi lần train lại).
- Nút Train lại dừng (`FAILED`) khi không đọc được MongoDB, thay vì âm thầm train và áp dụng model
  chỉ có dữ liệu sinh.
- `scripts/iot/train.py` không còn ghi đè model đóng sẵn bằng bản `v2` cấu hình mặc định; nay nó gọi
  `train_best_model.py`. `scripts/iot/evaluate.py` chấm model đóng sẵn trên bộ đánh giá độc lập.

---

## 10. Hạn chế cần ghi trong báo cáo

1. **Số liệu trên dữ liệu mô phỏng chỉ chứng minh model khớp với bộ mô phỏng**, chưa phải độ chính
   xác ở phòng thật. Dữ liệu thật mới có 65 giờ ở 1 phòng (~0,2% dữ liệu train).
2. Hai bộ mô phỏng cùng một hồ sơ tiêu thụ: thêm dữ liệu simulator IoT làm tăng số mẫu nhưng không
   thêm hành vi mới.
3. Giờ "bình thường" được chọn theo điểm rủi ro của hệ thống hiện tại (< 0,5), nên sự cố chưa bị
   phát hiện vẫn có thể lọt vào tập train.
4. Sự cố **nhẹ** (tăng 1,6–2 lần) mới bắt được khoảng 40–45%.
5. Dữ liệu simulator IoT hợp lệ hiện mới khoảng 50 giờ mỗi phòng, ít hơn 168 giờ lịch sử mà đặc
   trưng cần, nên các giờ đầu chuỗi thiếu lịch sử.

---

## 11. Bản đồ file

| File | Vai trò |
|---|---|
| `app/modules/anomaly/service.py` | Chấm điểm khi chạy: model + luật + lý do, nạp/đổi model |
| `app/modules/anomaly/feature_builder.py` | Dựng 19/18 đặc trưng điện/nước |
| `app/modules/anomaly/router.py`, `schemas.py` | API `/anomaly/*` |
| `training/profile.py`, `synthetic.py` | Hồ sơ tiêu thụ, sinh dữ liệu bình thường và kịch bản sự cố |
| `training/telemetry_data.py`, `provenance.py` | Đọc MongoDB, lọc giờ bình thường, kiểm tra nguồn gốc |
| `training/dataset.py` | Ghép chuỗi theo thiết bị, dựng 168 giờ lịch sử |
| `training/trainer.py` | Train 2 Isolation Forest (`split`/`full`), ghi manifest |
| `training/metrics.py` | Chỉ số độ tin cậy theo sự kiện |
| `training/jobs.py` | Cổng chất lượng, job "Train lại" |
| `training/registry.py` | Kho phiên bản model, lịch sử train |
| `scripts/train_best_model.py` | Pipeline train chính thức |
| `training/evaluation_sets.py` | Tập test: `EvaluationSetCatalog` (danh mục), `EvaluationSetBuilder` (sinh), `EvaluationSetRepository` (ghi/đọc file), `SeriesScorer` (chấm từng phòng cho giao diện) |
| `training/methodology.py` | `ModelMethodology`: lưới cấu hình duy nhất cho script + mô tả cách hoạt động cho giao diện |
| `scripts/iot/evaluate.py` | Chấm lại model đóng sẵn trên bộ test độc lập |
| `scripts/iot/export_test_data.py` | Xuất các tập test ra `app/modules/anomaly/test_sets/` |
| `tests/unit/modules/test_anomaly_*.py` | Test tự động (pytest) cho loader, train, cổng chất lượng, job train lại |
| `app/modules/anomaly/models/` | Model đóng sẵn + `model_manifest.json` + lịch sử |
