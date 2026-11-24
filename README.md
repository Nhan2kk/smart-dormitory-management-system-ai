<div align="center">

<img src=".github/assets/sdms-logo.png" alt="SDMS logo" width="120" />

# Smart Dormitory Management System

### Hệ thống quản lý ký túc xá thông minh — Dịch vụ AI

Trợ lý hỏi đáp nội quy, tra cứu thông tin theo quyền và phát hiện bất thường điện nước bằng học máy.

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/FastAPI-Service-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI Service" />
  <img src="https://img.shields.io/badge/Gemini-2.5_Flash-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini 2.5 Flash" />
  <img src="https://img.shields.io/badge/scikit--learn-Isolation_Forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn Isolation Forest" />
  <img src="https://img.shields.io/badge/MongoDB-Vector_Search-47A248?style=for-the-badge&logo=mongodb&logoColor=white" alt="MongoDB Vector Search" />
</p>

[Giới thiệu](#gioi-thieu) · [Điểm nổi bật](#diem-noi-bat) · [Chức năng](#chuc-nang) · [Kiến trúc](#kien-truc) · [Hệ sinh thái](#he-sinh-thai) · [Công nghệ](#cong-nghe)

</div>

---

<a id="gioi-thieu"></a>

## Giới thiệu

**SDMS – Smart Dormitory Management System** là hệ thống quản lý ký túc xá thông minh, số hóa toàn bộ vòng đời lưu trú của sinh viên: từ **đăng ký, xếp phòng, nhận phòng, đóng tiền, theo dõi điện nước** cho đến **chuyển phòng, trả phòng và hoàn tiền**. Hệ thống kết hợp **thiết bị IoT** đo điện nước tại từng phòng và **trí tuệ nhân tạo** để tự động hóa vận hành, phát hiện sớm sự cố và hỗ trợ sinh viên 24/7.

Repository này là **dịch vụ trí tuệ nhân tạo** của SDMS, đảm nhận ba nhiệm vụ cốt lõi: **hỏi đáp nội quy**, **tra cứu thông tin theo quyền** và **phát hiện bất thường điện nước**.

<a id="diem-noi-bat"></a>

## Điểm nổi bật

<table>
<tr>
<td width="50%" valign="top">

**Hỏi đáp nội quy có dẫn nguồn**<br/>
Trả lời dựa trên tài liệu chính thức, ghi rõ điều, mục để đối chiếu.

</td>
<td width="50%" valign="top">

**Tra cứu đúng quyền**<br/>
Trả lời bằng dữ liệu thật, chỉ trong phạm vi người hỏi được phép xem.

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Phát hiện bất thường**<br/>
Chấm điểm rủi ro điện nước từng phòng mỗi giờ, kèm lý do bằng tiếng Việt.

</td>
<td width="50%" valign="top">

**Tự cải thiện**<br/>
Huấn luyện lại từ giao diện, chỉ áp dụng mô hình mới khi đạt cổng chất lượng.

</td>
</tr>
</table>

<a id="doi-tuong"></a>

## Đối tượng sử dụng

| Vai trò | Công việc chính trên hệ thống |
|---|---|
| **Ban quản lý (BQL)** | Điều hành ký túc xá, mở đợt đăng ký, duyệt hồ sơ, cấu hình giá, theo dõi doanh thu và báo cáo |
| **Nhân viên** | Xử lý yêu cầu sửa chữa, kiểm tra phòng, xác minh sự cố IoT, hỗ trợ sinh viên |
| **Sinh viên** | Đăng ký ở, đóng tiền, theo dõi điện nước, gửi yêu cầu, trò chuyện với nhân viên và trợ lý AI |

<a id="chuc-nang"></a>

## Chức năng chính

### Trợ lý hỏi đáp nội quy

- BQL tải lên tài liệu nội quy; hệ thống tự kiểm tra, chia đoạn và lập chỉ mục tìm kiếm theo ngữ nghĩa.
- Sinh viên hỏi bằng ngôn ngữ tự nhiên, kể cả câu viết tắt hoặc chưa rõ ý — hệ thống tự diễn đạt lại để tìm chính xác hơn.
- Câu trả lời chỉ dựa trên nội dung tài liệu và **ghi rõ nguồn** (điều, mục).
- Khi không tìm thấy nội dung phù hợp, trợ lý nói rõ là không có thông tin thay vì tự suy đoán.

### Tra cứu thông tin theo quyền

- Hiểu câu hỏi về hóa đơn, công nợ, phòng ở, điện nước, yêu cầu…
- Chỉ dùng nguồn dữ liệu người hỏi **được phép xem**: sinh viên chỉ thấy thông tin của mình, BQL thấy theo phạm vi quản lý.
- Số liệu được kiểm chứng lại với dữ liệu gốc trước khi trả lời.
- Tự phân loại câu hỏi nội quy, câu hỏi dữ liệu và câu hỏi chung để chọn cách trả lời phù hợp.

### Phát hiện bất thường điện nước

- Mỗi giờ nhận số đo của từng phòng cùng lịch sử 7 ngày và số người đang ở.
- Hai mô hình học máy riêng cho **điện** và **nước**, học “thế nào là bình thường” nên không cần dữ liệu sự cố gán nhãn sẵn.
- Kết hợp luật nghiệp vụ cho dấu hiệu rõ ràng: sụt áp, nước chảy lúc rạng sáng, vượt mức cao nhất từng ghi nhận…
- Trả về điểm rủi ro từ 0 đến 1, mức cảnh báo và **lý do bằng tiếng Việt** để nhân viên xác minh.

### Vòng đời mô hình

- BQL yêu cầu huấn luyện lại ngay trên giao diện web.
- Mô hình mới chỉ được áp dụng khi tốt hơn mô hình hiện tại và vượt qua **cổng kiểm định chất lượng**.
- Kết luận “báo nhầm” hoặc “sự cố thật” của nhân viên trở thành dữ liệu cho lần huấn luyện sau.
- Lưu lịch sử mọi lượt huấn luyện kèm chỉ số đánh giá để so sánh.

<a id="kien-truc"></a>

## Kiến trúc tổng thể

Dịch vụ AI nằm trong hệ sinh thái SDMS như sau *(khối tô đậm là repository này)*:

```mermaid
flowchart LR
    SV([Sinh viên])
    QL([BQL / Nhân viên])
    WEB[Ứng dụng Web]
    MOB[Ứng dụng Di động]
    SRV[Máy chủ nghiệp vụ]
    IOT[Dịch vụ IoT]
    AI[Dịch vụ AI]
    DEV[Thiết bị đo tại phòng]

    QL --> WEB
    SV --> WEB
    SV --> MOB
    WEB --> SRV
    MOB --> SRV
    DEV --> SRV
    SRV <--> IOT
    IOT --> AI
    SRV --> AI

    classDef current fill:#0d1e4c,stroke:#0d1e4c,color:#ffffff,font-weight:bold
    classDef other fill:#eef2fb,stroke:#9aa8c7,color:#0d1e4c
    class WEB,MOB,SRV,IOT,AI,DEV other
    class AI current
```

<a id="he-sinh-thai"></a>

## Hệ sinh thái SDMS

| Thành phần | Repository | Vai trò |
|---|---|---|
| Ứng dụng Web | [smart-dormitory-management-system](https://github.com/Nhan2kk/smart-dormitory-management-system) | Trang quản trị cho BQL, nhân viên và cổng thông tin sinh viên |
| Máy chủ nghiệp vụ | [smart-dormitory-management-system-server](https://github.com/Nhan2kk/smart-dormitory-management-system-server) | Xử lý nghiệp vụ, phân quyền và dữ liệu trung tâm |
| Ứng dụng Di động | [smart-dormitory-management-system-mobile](https://github.com/Nhan2kk/smart-dormitory-management-system-mobile) | Ứng dụng dành cho sinh viên trên Android, iOS |
| Dịch vụ IoT | [smart-dormitory-management-system-iot](https://github.com/Nhan2kk/smart-dormitory-management-system-iot) | Thiết bị đo tại phòng, xử lý số liệu và đánh giá rủi ro điện nước |
| **Dịch vụ AI** | **smart-dormitory-management-system-ai** *(repository này)* | Trợ lý nội quy, tra cứu theo quyền và phát hiện bất thường |

<a id="cong-nghe"></a>

## Công nghệ sử dụng

| Hạng mục | Công nghệ |
|---|---|
| Ngôn ngữ | Python 3.12 |
| Framework | FastAPI |
| Mô hình ngôn ngữ | Google Gemini 2.5 Flash |
| Embedding | Gemini Embedding 001 |
| Tìm kiếm ngữ nghĩa | MongoDB Atlas Vector Search |
| Học máy | scikit-learn · Isolation Forest |
| Triển khai | Docker · Google Cloud · GitHub Actions |

---

<div align="center">

<img src=".github/assets/sdms-logo.png" alt="SDMS" width="40" />

**Smart Dormitory Management System**<br/>
<sub>Khóa luận tốt nghiệp · Hệ thống quản lý ký túc xá thông minh · 2026</sub>

</div>
