HƯỚNG DẪN ĐIỆN NƯỚC, THIẾT BỊ IOT VÀ CẢNH BÁO BẤT THƯỜNG

Chương I. Thiết bị đo điện nước IoT

Điều 1. Thiết bị IoT trong phòng KTX

Mỗi phòng KTX được gắn một bộ đo điện nước thông minh IoT dùng vi điều khiển ESP32. Bộ đo điện nước IoT đo điện (điện năng kWh, công suất, điện áp, dòng điện) và đo nước (lượng nước, lưu lượng, số phút có nước chảy).

Thiết bị IoT gửi số liệu điện nước của phòng về hệ thống mỗi giờ một lần. Số liệu được lưu lại để hiển thị cho sinh viên, Ban quản lý và để AI phát hiện bất thường.

Thiết bị IoT có ba trạng thái: Trực tuyến (online), Ngoại tuyến (offline, mất kết nối) và Cảnh báo (warning, đang có bất thường). Ban quản lý quản lý danh sách thiết bị ở mục Thiết bị IoT.

Chương II. Theo dõi điện nước của sinh viên

Điều 2. Xem điện nước của phòng

Sinh viên đang ở KTX xem điện nước của phòng mình ở tab Điện nước trên ứng dụng di động hoặc mục Điện nước trên web. Sinh viên chọn tháng cần xem để thấy lượng điện (kWh), lượng nước (m3) và chi phí tham khảo.

Số liệu điện nước là của cả phòng, không tách riêng từng sinh viên. Sinh viên chưa có phòng thì không xem được điện nước, hệ thống báo "Sinh viên chưa có phòng hiện tại".

Điều 3. Chi phí điện nước tham khảo

Chi phí điện nước hiển thị là ước tính tham khảo, tính từ lượng tiêu thụ của phòng nhân với bảng giá điện nước do Ban quản lý cấu hình. Đây không phải hóa đơn và hệ thống không tự thu tiền điện nước.

Chi phí tham khảo chỉ hiển thị cho tháng hiện tại. Với các tháng trước, ứng dụng chỉ hiện lượng tiêu thụ mà không hiện chi phí, vì sinh viên có thể đã chuyển phòng trong khoảng thời gian đó.

Chi phí tham khảo không hiển thị khi chưa có bảng giá cho tháng đó, khi bảng giá thay đổi giữa tháng, hoặc khi chưa có số đo của phòng.

Điều 4. Bảng giá điện nước

Ban quản lý cấu hình giá điện và giá nước ở mục Cấu hình giá điện nước. Mỗi bảng giá có ngày bắt đầu hiệu lực; không được có hai bảng giá cùng loại bắt đầu cùng một ngày.

Bảng giá điện nước có hai kiểu: giá một mức (một đơn giá cho mọi lượng dùng) và giá bậc thang (lũy tiến). Với giá bậc thang, lượng dùng được chia vào từng bậc, mỗi bậc nhân với đơn giá của bậc đó rồi cộng lại; bậc cuối không giới hạn.

Ví dụ minh họa cách tính giá bậc thang (đơn giá chỉ để minh họa, không phải giá đang áp dụng): bậc 1 từ 0 đến 50 kWh giá 1.800đ, bậc 2 từ 50 kWh trở lên giá 2.000đ. Phòng dùng 80 kWh thì chi phí = 50 × 1.800 + 30 × 2.000 = 150.000đ.

Chương III. Phát hiện bất thường điện nước

Điều 5. Hệ thống phát hiện bất thường như thế nào

Mỗi giờ, khi nhận số liệu điện nước của một phòng, hệ thống chấm điểm rủi ro từ 0 đến 1 bằng hai cách: luật nghiệp vụ (ngưỡng an toàn) và mô hình AI học máy. Điểm rủi ro cuối cùng là điểm cao nhất trong các cách chấm.

Điểm rủi ro từ 0,70 trở lên được coi là bất thường và tạo cảnh báo sự cố. Điểm từ 0,85 trở lên là mức Nguy hiểm, từ 0,70 đến dưới 0,85 là mức Cảnh báo, dưới 0,70 là bình thường.

Điều 6. Các luật an toàn về điện

- Công suất đỉnh từ 2.200W trở lên: mức Nguy hiểm, nguy cơ chập cháy hoặc nhảy cầu dao (loại sự cố quá tải).
- Công suất đỉnh từ 2.000W đến dưới 2.200W: mức Cảnh báo, công suất tiêu thụ cao bất thường.
- Điện áp thấp nhất dưới 190V: mức Cảnh báo, sụt áp lưới điện.
- Điện áp trung bình trên 242V: mức Cảnh báo, quá áp lưới điện, nguy cơ hỏng thiết bị.

Điều 7. Các luật an toàn về nước

- Lưu lượng nước đỉnh từ 20 lít/phút trở lên: mức Nguy hiểm, nguy cơ vỡ đường ống.
- Lưu lượng nước đỉnh từ 12 đến dưới 20 lít/phút: mức Cảnh báo, lưu lượng nước cao bất thường.
- Từ 1 giờ đến 5 giờ sáng, nước chảy liên tục từ 15 phút trở lên với lưu lượng trung bình từ 0,2 lít/phút: mức Cảnh báo, nghi rò rỉ nước ban đêm (ví dụ vòi hoặc bồn cầu rò).

Điều 8. Mô hình AI phát hiện bất thường

Mô hình AI phát hiện bất thường điện nước dùng thuật toán Isolation Forest, gồm một mô hình cho điện và một cho nước. Mô hình chỉ học "thế nào là bình thường" từ dữ liệu sử dụng bình thường, nên không cần dữ liệu sự cố có sẵn để huấn luyện.

Mô hình AI so sánh số liệu giờ hiện tại với lịch sử 168 giờ (7 ngày) gần nhất của phòng, cùng giờ tuần trước, giờ trong ngày, ngày trong tuần và số sinh viên đang ở phòng. Giờ nào lạ hơn mọi giờ bình thường mô hình từng thấy thì bị chấm rủi ro cao.

Khi không biết số người đang ở phòng hoặc số liệu kém chất lượng, hệ thống chỉ dùng luật nghiệp vụ, không dùng mô hình AI, để tránh đoán sai.

Mô hình AI phát hiện bất thường có thể được huấn luyện lại trên dữ liệu mới (nút Train lại ở mục Model AI hoặc script huấn luyện) và chỉ được thay thế khi mô hình mới đạt ngưỡng chất lượng và không kém mô hình đang chạy. Ban quản lý xem lịch sử huấn luyện ở mục Model AI.

Điều 9. Các loại sự cố IoT

Các loại sự cố IoT gồm: Quá tải điện, Sụt áp, Quá áp, Điện tiêu thụ cao bất thường, Nghi rò rỉ nước, Nước tiêu thụ cao bất thường, Lỗi cảm biến, Thiết bị mất kết nối và Bất thường chưa xác định.

Chương IV. Cảnh báo và xử lý sự cố IoT

Điều 10. Ai nhận cảnh báo sự cố IoT

Khi phát hiện sự cố, hệ thống gửi thông báo "[CẢNH BÁO IOT] Phát hiện ... tại phòng ..." tới tất cả nhân viên, quản trị viên và các sinh viên đang ở phòng xảy ra sự cố. Thông báo ghi mức độ, điểm rủi ro và nguyên nhân nhận diện.

Cảnh báo mức Nguy hiểm được gửi với mức ưu tiên Khẩn cấp; mức Cảnh báo được gửi với mức ưu tiên Quan trọng.

Bất thường kéo dài nhiều giờ liên tiếp (ví dụ rò nước suốt đêm) được gộp vào cùng một sự cố còn mở của phòng, không gửi thông báo lặp lại mỗi giờ. Hệ thống chỉ báo lại khi sự cố nâng lên mức Nguy hiểm.

Điều 11. Sinh viên cần làm gì khi nhận cảnh báo

Khi nhận cảnh báo điện, sinh viên nên tắt bớt thiết bị công suất lớn (bếp điện, ấm siêu tốc, máy sưởi...), kiểm tra mùi khét hoặc ổ cắm nóng và báo ngay Ban quản lý nếu thấy nguy hiểm.

Khi nhận cảnh báo nước, sinh viên nên kiểm tra vòi nước, bồn cầu, đường ống trong phòng, khóa van nếu thấy rò rỉ và gửi yêu cầu hỗ trợ bảo trì loại Nước nếu cần sửa chữa.

Sinh viên xem chi tiết sự cố IoT bằng cách mở thông báo cảnh báo trong Hộp thông báo.

Điều 12. Ban quản lý xử lý sự cố IoT

Sự cố IoT có ba trạng thái: Mới (OPEN), Đã tiếp nhận (ACKNOWLEDGED) và Đã xử lý (RESOLVED). Ban quản lý theo dõi ở mục Cảnh báo AI, tiếp nhận sự cố đang mới, kiểm tra thực tế rồi đánh dấu đã xử lý.

Khi đóng sự cố IoT, nhân viên ghi kết luận: Sự cố thật, Báo nhầm, hoặc Chưa rõ. Các kết luận này dùng để đo độ chính xác thực tế của AI và làm dữ liệu khi huấn luyện lại mô hình.

Một số sự cố tự đóng khi số liệu trở lại bình thường. Riêng sự cố Nghi rò rỉ nước, Lỗi cảm biến và Thiết bị mất kết nối luôn phải được nhân viên kiểm tra và đóng thủ công.
