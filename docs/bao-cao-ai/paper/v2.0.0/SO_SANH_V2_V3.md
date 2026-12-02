# Kết quả thực nghiệm: model đang vận hành (v3) so với v2.0.0

> **Model đang vận hành:** `v3-iforest-20261130T145728Z`, train lại từ giao diện ngày 30/11/2026.
> **Model cũ dùng trong bản bài báo trước:** `v2.0.0-iforest`.
> Mọi số liệu tính bằng `scripts/iot/paper_experiments.py`. Các đường dẫn bên dưới tính từ `docs/bao-cao-ai/paper/`: số của v3 nằm trong `results/`, số của v2 nằm trong `v2.0.0/results/`.

---

## 0. Các file số liệu

| Thực nghiệm | Model v3 (dùng cho bài) | Model v2.0.0 (đối chiếu) | Lệnh chạy lại |
|---|---|---|---|
| Kiểm tra dựng lại v3 | `results/v3_reproduction.json` | — | `paper_experiments.py rebuild-v3` |
| Kết quả chính (bootstrap 200) | `results/main.json` | (trong bài bản trước) | `paper_experiments.py main-results` |
| **So sánh thuật toán** | `results/baselines.json` | `v2.0.0/results/baselines.json` | `paper_experiments.py baselines` |
| **Độ nhạy theo hồ sơ** | `results/sensitivity.json` | `v2.0.0/results/sensitivity.json` | `paper_experiments.py sensitivity` |
| Sự cố lệch định nghĩa gốc | `results/ood.json` | `v2.0.0/results/ood.json` | `paper_experiments.py ood` |
| Sự cố nhẹ + CUSUM | `results/mild.json` | `v2.0.0/results/mild.json` | `paper_experiments.py mild` |
| Dữ liệu thật (shadow) | `results/real.json` | `v2.0.0/results/real.json` | `paper_experiments.py real` |
| Thích nghi trên dữ liệu thật | `results/real_adapt.json` | `v2.0.0/results/real_adapt.json` | `paper_experiments.py real-adapt` |
| Hình vẽ | `figures/*.png` | — | `paper_figures.py` |

Muốn chạy lại bằng model v2, thêm `--model v2`.

---

## 1. Model v3 khác v2.0.0 ở đâu

| | v2.0.0 | v3 (đang vận hành) |
|---|---|---|
| Dữ liệu train | 16.920 giờ, chỉ sinh mô phỏng | 74.152 giờ: 36.288 sinh mô phỏng + 37.452 thiết bị mô phỏng IoT + **412 giờ thật A101** |
| Cách train | 70% dữ liệu, hiệu chỉnh trên 10% (2.430 giờ) | 100% dữ liệu; bảng phân vị lấy từ đánh giá chéo theo thời gian (5 lát) |
| Cấu hình | 200 cây, 256 mẫu/cây, seed 42 | Giống hệt |
| Có trên máy chủ không | Model đóng sẵn trong repo | Model trong kho model của máy chủ; dựng lại trên máy và **trùng khớp** với bản trên máy chủ (ma trận nhầm lẫn 3163/1/1373/82169, PR-AUC 0,826) |

**Cách giải thích khi được hỏi "sao biết dựng lại đúng model đang chạy":** dữ liệu dựng lại khớp từng con số với trang Model AI (44.002 bản ghi quét, 37.864 giữ lại, 412 giờ thật, 634 giờ gần sự cố, 215 giờ của sự cố đã xác nhận). Model train với seed cố định, nên chấm bộ độc lập ra đúng kết quả của nút "Đánh giá lại" trên máy chủ. File joblib khác dấu vân tay chỉ vì được ghi trên Windows thay vì Linux; nội dung chấm điểm giống hệt.

---

## 2. Kết quả chính (bộ độc lập, 7 loại sự cố)

| Chỉ số | v2.0.0 | v3 | Thay đổi |
|---|---|---|---|
| Recall (sự cố bắt được) | 168/168 | 168/168 | bằng |
| Precision | 96,64% (518/536) | **99,81% (525/526)** | tốt hơn |
| F1 [KTC 95%] | 0,983 [0,966; 0,994] | **0,999 [0,997; 1,000]** | tốt hơn |
| Báo nhầm/phòng/ngày [KTC 95%] | 0,0064 [0,0023; 0,0126] | **0,0003 [0; 0,0009]** | giảm ~20 lần |
| Số giờ báo nhầm / 82.170 giờ | 22 | **1** | |
| PR-AUC / ROC-AUC | 0,840 / 0,928 | 0,826 / 0,923 | hơi kém |
| Recall theo giờ | 71,65% | 69,73% | hơi kém |
| Sự cố nhẹ | 22/48 (45,8%) | 20/48 (41,7%) | kém hơn |
| Bồn cầu rỉ: tỷ lệ giờ bắt được / độ trễ | 57,6% / 2 giờ | 55,5% / **7 giờ** | kém hơn |

Ứng viên của cổng chất lượng (cùng dữ liệu v3, học 70%) trên tập 1+2: 168/168, 517/533 (97,00%), F1 0,985, báo nhầm 0,0038.

**Cách giải thích:** v3 **ít báo nhầm hơn hẳn** nhưng **thận trọng hơn**. Lý do: ngưỡng 0,70 được neo vào "giờ bình thường lạ nhất từng thấy". Dữ liệu train tăng từ 16.920 lên 74.152 giờ thì giờ lạ nhất càng cực đoan, nên model chỉ cảnh báo khi rất chắc chắn. Đây là đánh đổi có chủ đích: nhân viên ít bị làm phiền hơn, đổi lại các sự cố âm thầm (rỉ nhỏ, tăng nhẹ) được phát hiện chậm hơn.

---

## 3. Thí nghiệm 1: Độ nhạy theo hồ sơ tiêu thụ

**Làm gì:** giữ nguyên model, sinh lại bộ độc lập với hồ sơ tiêu thụ đã bị thay đổi (13 cấu hình lệch + 1 gốc = 14), đo báo nhầm. Sau đó **hiệu chỉnh lại mà không train lại** (giữ nguyên cây, tính lại mức nền, dải bình thường, giá trị lớn nhất, bảng phân vị) trên 8 hoặc 28 ngày dữ liệu của hồ sơ mới, rồi đo lại.

**Mục đích:** trả lời câu hỏi "model có chỉ đúng khi dữ liệu giống hệt mô phỏng không".

### 3.1 Bảng so sánh (báo nhầm/phòng/ngày; cổng ≤ 0,05 và precision ≥ 90%)

| Hồ sơ | v2 giữ nguyên | v3 giữ nguyên | v2 sau 28 ngày hiệu chỉnh | v3 sau 28 ngày hiệu chỉnh |
|---|---|---|---|---|
| Gốc | 0,0064 ✓ | **0,0003** ✓ | 0,0216 ✓ | 0,0228 ✓ |
| Điện/người ×0,7 | 0,0041 ✓ | **0,0003** ✓ | 0,0158 ✓ | 0,0155 ✓ |
| Điện/người ×1,3 | 0,187 ✗ | **0,042** ✗ (precision 84,8%) | 0,0222 ✓ | 0,0216 ✓ |
| Điện/người ×1,5 | 1,17 ✗ | **0,67** ✗ | 0,0225 ✓ | 0,0213 ✓ |
| Điện chờ 3–10 W | 1,69 ✗ | 1,63 ✗ | 0,0231 ✓ | 0,0240 ✓ |
| Tần suất nước ×0,7 | 0,0029 ✓ | **0,0003** ✓ | 0,0240 ✓ | 0,0257 ✓ |
| Tần suất nước ×1,3 | 0,048 ✗ (precision 78,8%) | **0,0085** ✓ | 0,0158 ✓ | 0,0164 ✓ |
| Tần suất nước ×1,5 | 0,158 ✗ | **0,055** ✗ | 0,0169 ✓ | 0,0172 ✓ |
| Lượng nước ×1,2 | 0,032 ✗ (precision 84,3%) | **0,0085** ✓ | 0,0199 ✓ | 0,0213 ✓ |
| Lịch muộn 2 giờ | 0,0105 ✓ | **0,0015** ✓ | 0,0435 ✗ | 0,0432 ✗ |
| Mùa thi (+20% điện tối) | 0,0277 ✓ | **0,0053** ✓ | 0,0234 ✓ | 0,0240 ✓ |
| Nhiễu 5% + mất 2% giờ | 0,0104 ✓ | **0,0018** ✓ | 0,0200 ✓ | 0,0235 ✓ |
| Phòng có điều hòa | 12,4 ✗ | 12,6 ✗ | 0,0099 ✓ | 0,0158 ✓ |
| Kết hợp (điện ×1,3, nước ×1,3, muộn 2h, nhiễu 5%) | 0,270 ✗ | **0,078** ✗ | 0,0387 ✗ | 0,0378 ✗ |
| **Số cấu hình đạt cổng** | **6/14** | **8/14** | **12/14** | **12/14** |

Recall giữ 168/168 ở **mọi** cấu hình của cả hai model.
Hiệu chỉnh 8 ngày: báo nhầm 0,06–0,19 ở mọi cấu hình, chưa đạt cổng với cả hai model.

### 3.2 Cách giải thích
1. **v3 bền hơn v2 khi tiêu thụ tăng vừa phải** (điện ×1,3; nước ×1,3–1,5; kết hợp): báo nhầm giảm 3–5 lần. Lý do là v3 học thêm 37.452 giờ của thiết bị mô phỏng IoT (cùng hồ sơ nhưng khác bộ sinh số ngẫu nhiên), nên dải bình thường rộng hơn.
2. **Khi lệch xa** (điện ×1,5, điện chờ cao, phòng có điều hòa), **cả hai đều hỏng** như nhau. Học thêm dữ liệu cùng một hồ sơ không giúp được những trường hợp này.
3. **Cách khắc phục đã được chứng minh:** hiệu chỉnh lại trên **28 ngày** dữ liệu của tòa/phòng mới, không cần train lại, đưa 12/14 cấu hình về đạt cổng với cả hai model. 8 ngày thì chưa đủ.
4. **Hai cấu hình vẫn không đạt sau hiệu chỉnh** (lịch muộn 2 giờ và kịch bản kết hợp): precision chỉ 82–83%, vì luật rò nước ban đêm (1h–5h) đụng giờ sinh hoạt của người thức khuya.
5. **Ý nghĩa thực tế:** con số 99,81% precision chỉ đúng khi phòng thật giống hồ sơ mô phỏng. Khi lắp cho tòa mới cần chạy shadow và hiệu chỉnh khoảng 4 tuần trước khi bật cảnh báo.

---

## 4. Thí nghiệm 2: So sánh thuật toán

**Làm gì:** thay Isolation Forest bằng z-score, One-Class SVM, LOF, Autoencoder, giữ nguyên đặc trưng, luật, cách hiệu chỉnh phân vị và ngưỡng 0,70. Siêu tham số chọn trên tập 1+2; với v3, cấu hình thắng được train lại trên 100% dữ liệu như model vận hành, rồi chấm bộ độc lập. Thêm hai cấu hình chỉ dùng luật để biết phần đóng góp của học máy.

### 4.1 Chọn siêu tham số trên tập 1+2 (dữ liệu của v3, học 70%)

| Cấu hình | Precision | F1 | Báo nhầm/phòng/ngày | PR-AUC | Đạt cổng |
|---|---|---|---|---|---|
| z-score | 98,26% | 0,991 | 0,0021 | 0,944 | ✓ |
| OCSVM ν=0,01 | 96,46% | 0,982 | 0,0062 | 0,988 | ✓ |
| **OCSVM ν=0,05** | 96,86% | 0,984 | 0,0043 | 0,983 | ✓ |
| LOF k=20 | 87,68% | 0,934 | 0,1116 | 0,831 | ✗ |
| **LOF k=50** | 96,73% | 0,983 | 0,0296 | 0,979 | ✓ |
| **AE 16-8-16** | 95,27% | 0,976 | 0,0086 | 0,952 | ✓ |
| AE 32-16-32 | 94,47% | 0,972 | 0,0193 | 0,926 | ✓ |
| *(Isolation Forest, ứng viên v3)* | 97,00% | 0,985 | 0,0038 | 0,820 | ✓ |

### 4.2 Kết quả trên bộ độc lập — model v3 (mọi thuật toán học 100% dữ liệu như model vận hành)

| Phương pháp (mô hình + luật) | Recall | Precision | F1 | Báo nhầm | Recall giờ | PR-AUC | Đạt cổng | Chỉ điểm mô hình | Train / chấm 1 giờ |
|---|---|---|---|---|---|---|---|---|---|
| Chỉ luật IoT | 120/168 | 100% | 0,833 | 0 | 14,81% | — | ✗ (5/7 loại) | — | — |
| Mọi luật, không học máy | 168/168 | 99,81% | 0,999 | 0,0003 | 69,71% | — | ✓ | — | — |
| z-score | 168/168 | 99,62% | 0,998 | 0,0006 | 71,12% | 0,953 | ✓ | 47/168 | 17 s / 0,4 µs |
| OCSVM ν=0,05 | 168/168 | **73,15%** | 0,845 | **0,0327** | **94,60%** | 0,982 | ✗ (precision) | **146/168** | 443 s / 494 µs |
| LOF k=50 | 168/168 | 99,81% | 0,999 | 0,0003 | 70,70% | **0,973** | ✓ | 68/168 | 92 s / 141 µs |
| Autoencoder 16-8-16 | 168/168 | 99,82% | 0,999 | 0,0003 | 70,57% | 0,949 | ✓ | 44/168 | 288 s / 1,0 µs |
| **Isolation Forest (v3)** | 168/168 | 99,81% | 0,999 | 0,0003 | 69,73% | 0,826 | ✓ | **7/168** | 43 s / 14 µs |

Bồn cầu rỉ (trễ / tỷ lệ giờ bắt được): IF 7 giờ / 55,5%; LOF 7 giờ / 58%; AE 6 giờ / 57,7%; z-score 7 giờ / 59,1%; **OCSVM 0 giờ / 100%**.
Sự cố nhẹ: IF, LOF, AE 20/48; z-score 21/48; OCSVM 26/48.
Train lại IF qua cùng quy trình cho bảng phân vị **trùng khớp** với model vận hành (`reproducibility`).

### 4.3 Cách giải thích (v3)
1. **Luật gánh gần như toàn bộ.** Riêng các luật (IoT + luật học theo số người của AI) đã đạt 168/168 với 1 giờ báo nhầm. Thêm Isolation Forest **không bắt thêm sự kiện nào**, recall theo giờ chỉ tăng từ 69,71% lên 69,73%.
2. **Isolation Forest đứng riêng chỉ bắt 7/168** (v2 là 28/168). Lý do: ngưỡng 0,70 neo vào giờ bình thường lạ nhất trong 74 nghìn giờ, nên nhánh này gần như chỉ báo khi số đo cực đoan.
3. **LOF và Autoencoder ngang IF** về mọi chỉ số vận hành (1 giờ báo nhầm, F1 0,999) nhưng **xếp hạng điểm tốt hơn** (PR-AUC 0,95–0,97 so với 0,83). Nếu muốn đổi thuật toán, đây là ứng viên an toàn.
4. **OCSVM bắt nhiều nhất** (94,6% số giờ, bồn cầu rỉ trễ 0 giờ, 26/48 sự cố nhẹ) nhưng **trượt cổng** vì báo nhầm 0,033 và precision 73%. Điều đáng chú ý: trên tập 1+2 (học 70%) OCSVM vẫn đạt cổng với báo nhầm 0,0043; khi học 100% dữ liệu và hiệu chỉnh bằng đánh giá chéo thì báo nhầm tăng mạnh, tức OCSVM kém ổn định với cách hiệu chỉnh này.
5. **Lý do vẫn giữ Isolation Forest:** ít báo nhầm, chấm nhanh (14 µs so với 141–494 µs của LOF/OCSVM), và đã chạy thật trên hệ thống. Đóng góp chính của bài là **khung đặc trưng theo số người + hiệu chỉnh + luật học từ dữ liệu bình thường**, không phải bản thân thuật toán cây.

### 4.4 So sánh với v2.0.0
| | v2.0.0 | v3 |
|---|---|---|
| IF đứng riêng | 28/168 | 7/168 |
| IF + luật: precision / báo nhầm | 96,64% / 0,0064 | 99,81% / 0,0003 |
| OCSVM + luật | đạt cổng, báo nhầm 0,0131 | trượt cổng, báo nhầm 0,0327 |
| LOF + luật | trượt cổng (precision 85%) | đạt cổng, ngang IF |
| Autoencoder + luật | đạt cổng, báo nhầm 0,0202 | đạt cổng, ngang IF |

Thứ hạng giữa các thuật toán **đổi theo dữ liệu train và cách hiệu chỉnh**. Đây là thêm một lý do để nói rằng đóng góp nằm ở khung xử lý, còn thuật toán có thể thay.

Kết quả của **v2.0.0** (bản cũ, để đối chiếu, `v2.0.0/results/baselines.json`):

| Phương pháp (mô hình + luật) | Recall | Precision | F1 | Báo nhầm | Recall giờ | PR-AUC | Chỉ điểm mô hình |
|---|---|---|---|---|---|---|---|
| Chỉ luật IoT | 120/168 | 100% | 0,833 | 0 | 14,81% | — | — |
| Mọi luật, không học máy | 168/168 | 97,33% | 0,987 | 0,0053 | 71,43% | — | — |
| z-score | 168/168 | 92,59% | 0,962 | 0,0134 | 71,60% | 0,956 | 50/168 |
| OCSVM ν=0,05 | 168/168 | 90,36% | 0,949 | 0,0131 | 91,23% | 0,983 | 139/168 |
| LOF k=50 | 168/168 | 85,22% | 0,920 | 0,0140 | 96,52% | 0,983 | 148/168 |
| Autoencoder 16-8-16 | 168/168 | 90,45% | 0,950 | 0,0202 | 94,66% | 0,976 | 140/168 |
| Isolation Forest v2.0.0 | 168/168 | 96,64% | 0,983 | 0,0064 | 71,65% | 0,840 | 28/168 |

---

## 5. Các thí nghiệm khác (v3 so với v2)

| Thí nghiệm | v2.0.0 | v3 | Giải thích |
|---|---|---|---|
| Rò nước đêm yếu | 23/24 | 23/24 | Luật đêm 1h–5h vẫn chạm 0,2 L/phút |
| Rò nước ban ngày | 3/24 | 3/24 | Luật rò chỉ xét 1h–5h, ban ngày lẫn vào lượng dùng → **cần luật mới** |
| Quá tải ngắt quãng | 22/24 | 20/24 | Luật IoT bắt 19/24; v3 thận trọng hơn |
| Công tơ kẹt khác 0 | 1/24 | 1/24 | Số đo không đổi nhưng nằm trong dải → **cần luật mới** |
| Phòng trống 1 người dùng 50% | 24/24 | 24/24 | Đặc trưng theo số người vẫn hiệu quả |
| Sự cố nhẹ ở ngưỡng 0,70 | 22/48, báo nhầm 0,0055 | 20/48, báo nhầm 0,0009 | v3 thận trọng hơn |
| Hạ ngưỡng để bắt ~2/3 sự cố nhẹ | 0,45 → 0,23 báo nhầm | 0,40 → 0,42 báo nhầm | Đều vượt cổng nhiều lần |
| CUSUM mức "theo dõi" | Không bắt thêm | Không bắt thêm | Tăng 1,6–2 lần trong 24 giờ khó tách khỏi dao động tự nhiên |
| Shadow 1.047 giờ thật (bản chưa thấy giờ thật) | 3,23 giờ/ngày | 3,23 giờ/ngày | Cảnh báo trên phòng thật đến từ **luật**, ngưỡng luật học từ cùng hồ sơ nên trùng nhau; 130/141 giờ từ nhánh nước, chủ yếu xung nhiễu YF-S201 |
| Model v3 đúng bản đang chạy trên cùng 1.047 giờ | — | 135 giờ cảnh báo | Đã học 412 giờ thật nên ngưỡng lưu lượng nhóm 3 người tăng 9,0 → 9,87 L/phút |
| 26 giờ thật **sau** lúc train v3 | — | 6 giờ cảnh báo | Mẫu nhỏ; cho thấy vẫn cần lọc xung cảm biến và hiệu chỉnh theo phòng |
| Thích nghi trên nửa sau dữ liệu thật: chưa hiệu chỉnh | 2,98 giờ/ngày | 2,79 giờ/ngày | |
| Thích nghi: hiệu chỉnh theo phòng + ngưỡng lưu lượng IoT theo phòng | 0,82 giờ/ngày, 165/165 sự cố chèn | 0,82 giờ/ngày, 165/165 sự cố chèn | Hiệu chỉnh theo phòng là bước quyết định |

**Lưu ý phương pháp:** v3 đã học 412 giờ thật trước 30/11. Vì vậy mọi đánh giá trên dữ liệu thật dùng một bản v3 **train lại cùng cấu hình nhưng bỏ các giờ thật sẽ được đánh giá**, để không "chấm bài đã xem đáp án".

---

## 6. Ba câu dễ bị hỏi và cách trả lời

1. **"Model mới tốt hơn hay kém hơn?"** Ít báo nhầm hơn khoảng 20 lần, precision 99,81%, và bền hơn khi tiêu thụ tăng vừa phải. Đổi lại, nó thận trọng hơn với sự cố âm thầm (bồn cầu rỉ trễ 7 giờ, sự cố nhẹ 41,7%). Đây là đánh đổi, không phải tốt hơn ở mọi mặt.
2. **"Sao kết quả trên phòng thật không đổi?"** Vì cảnh báo trên phòng thật đến từ luật, không từ Isolation Forest. Muốn cải thiện thì phải lọc xung cảm biến nước và hiệu chỉnh theo phòng, không phải train lại.
3. **"Sao số trên tập 1+2 lấy từ ứng viên?"** Vì model vận hành học 100% dữ liệu, đã thấy tập 1. Cổng chất lượng của hệ thống cũng chấm đúng ứng viên này trước khi cho phép áp dụng model.
