# Kết quả đánh giá model v2.0.0-iforest

Ngưỡng cảnh báo ML: 0.7. Dữ liệu: 104,058 giờ bình thường, 5,688 giờ bất thường, 234 chuỗi phòng, 216 sự cố mô phỏng. Khoảng tin cậy 95%: bootstrap 200 lần theo phòng.

## Chỉ số tổng

| Chỉ số | Chỉ ML | ML + luật |
|---|---|---|
| Precision | 0.9664 [0.9341 – 0.9887] | 0.9664 [0.9341 – 0.9887] |
| Recall | 1.0000 [1.0000 – 1.0000] | 1.0000 [1.0000 – 1.0000] |
| F1 | 0.9829 [0.9659 – 0.9943] | 0.9829 [0.9659 – 0.9943] |
| PR-AUC | 0.8391 [0.8123 – 0.8647] | 0.8395 [0.8125 – 0.8651] |
| ROC-AUC | 0.9278 [0.9059 – 0.9478] | 0.9278 [0.9059 – 0.9478] |
| Báo nhầm / phòng / ngày | 0.0064 [0.0023 – 0.0126] | 0.0064 [0.0023 – 0.0126] |

## Theo loại sự cố (ML + luật)

| Loại | Số sự cố | Recall | Recall theo giờ | Độ trễ trung vị (giờ) |
|---|---|---|---|---|
| Điện tăng nhẹ (mức nhẹ) | 24 | 0.667 | 0.090 | 10.5 |
| Nước tăng nhẹ (mức nhẹ) | 24 | 0.250 | 0.017 | 14.5 |
| Rò nước ban đêm | 24 | 1.000 | 1.000 | 0.0 |
| Quá tải điện | 24 | 1.000 | 1.000 | 0.0 |
| Vỡ ống nước | 24 | 1.000 | 1.000 | 0.0 |
| Bồn cầu chảy liên tục | 24 | 1.000 | 0.576 | 2.0 |
| Cảm biến bị treo | 24 | 1.000 | 1.000 | 0.0 |
| Ở thêm người không đăng ký | 24 | 1.000 | 0.759 | 0.0 |
| Sụt áp | 24 | 1.000 | 1.000 | 0.0 |

## Ma trận nhầm lẫn (theo giờ, ML + luật)

| | Dự đoán bình thường | Dự đoán bất thường |
|---|---|---|
| Thực tế bình thường | TN = 82,148 | FP = 22 |
| Thực tế bất thường | FN = 1,286 | TP = 3,250 |

_Số liệu trên dữ liệu mô phỏng, không phải độ chính xác trên phòng thật._
