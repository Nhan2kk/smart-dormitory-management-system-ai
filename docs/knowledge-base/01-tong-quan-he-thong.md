HƯỚNG DẪN TỔNG QUAN HỆ THỐNG QUẢN LÝ KÝ TÚC XÁ THÔNG MINH (SDMS)

Chương I. Giới thiệu hệ thống

Điều 1. Hệ thống dùng để làm gì

Hệ thống Quản lý Ký túc xá Thông minh (SDMS) giúp sinh viên đăng ký chỗ ở ký túc xá (KTX), thanh toán, nhận phòng, chuyển phòng, trả phòng, gửi yêu cầu sửa chữa, theo dõi điện nước và nhận thông báo từ Ban quản lý (BQL) KTX.

Hệ thống SDMS cũng giúp Ban quản lý KTX quản lý sinh viên, tòa, tầng, phòng, giường, tài sản phòng, đợt đăng ký, các yêu cầu của sinh viên, hóa đơn, thiết bị đo điện nước IoT và cảnh báo bất thường do AI phát hiện.

Điều 2. Các vai trò người dùng

Hệ thống SDMS có ba vai trò: Sinh viên, Nhân viên và Quản trị viên (Admin).

- Sinh viên chỉ xem và thao tác trên dữ liệu của chính mình: đăng ký KTX, nhận phòng, gửi yêu cầu, xem hóa đơn, xem điện nước của phòng mình đang ở.
- Nhân viên BQL xử lý nghiệp vụ hằng ngày như duyệt yêu cầu chuyển phòng, trả phòng, sửa chữa, quản lý phòng và gửi thông báo. Mỗi nhân viên chỉ làm được những việc nằm trong quyền được cấp.
- Quản trị viên có toàn quyền, kể cả phân quyền cho nhân viên, quản lý tài khoản và xem nhật ký hệ thống.

Điều 3. Các ứng dụng của hệ thống

Sinh viên có thể dùng ứng dụng di động (mobile app) hoặc trang web. Nhân viên và quản trị viên dùng trang web quản lý.

Ứng dụng di động của sinh viên có thanh điều hướng dưới cùng gồm: Trang chủ, Điện nước, nút tròn ở giữa để mở Trợ lý AI, Yêu cầu và Cá nhân.

Trên trang chủ ứng dụng di động, sinh viên có các lối tắt: Nhận phòng, Hồ sơ lưu trú, Công nợ, Điện nước, Báo sự cố sửa chữa, Trợ lý AI và Thông báo.

Trên trang web, sinh viên có các mục menu: Tổng quan, Hộp thông báo, Đăng ký KTX, Nhận phòng, Hồ sơ lưu trú, Điện nước, Công nợ, Yêu cầu của tôi và Hồ sơ cá nhân.

Điều 4. Các chức năng trên trang web quản lý của BQL

Trang web quản lý của BQL có các nhóm chức năng: Tổng quan; Sinh viên; Cơ sở vật chất (Quản lý tòa, Quản lý tầng, Quản lý phòng, Tài sản phòng); Hồ sơ lưu trú; Quản lý yêu cầu (chuyển phòng, trả phòng, hỗ trợ và bảo trì).

Trang web quản lý của BQL còn có: Thông báo (Hộp thông báo, Quản lý thông báo, Gửi thông báo); Quản lý đăng ký (Cấu hình đợt đăng ký, Danh sách đăng ký); Điện - nước (Quản lý điện nước, Cấu hình giá điện nước); Thiết bị IoT; Cảnh báo AI; Trợ lý AI; Thanh toán.

Phần cấu hình hệ thống của trang web quản lý gồm: Phân quyền, Quy định KTX, Cấu hình Chat AI, Nhật ký hệ thống, Model AI và các báo cáo thống kê (phòng ở, công suất phòng, điện nước, công nợ, doanh thu).

Chương II. Vòng đời ở KTX của một sinh viên

Điều 5. Các bước từ lúc đăng ký đến lúc rời KTX

Vòng đời ở KTX của sinh viên gồm các bước: (1) đăng ký KTX trong đợt đăng ký đang mở và chọn giường; (2) thanh toán tiền phòng trong thời hạn giữ chỗ; (3) làm thủ tục nhận phòng; (4) ở KTX, trong thời gian này có thể gửi yêu cầu sửa chữa hoặc chuyển phòng; (5) gửi yêu cầu trả phòng khi muốn rời KTX.

Sinh viên chỉ được xem là đang ở KTX khi đã có hồ sơ lưu trú hiện hành. Hồ sơ lưu trú được tạo ngay khi thanh toán đăng ký KTX thành công.

Sinh viên chưa đăng ký KTX hoặc đã trả phòng thì không tạo được yêu cầu chuyển phòng, yêu cầu trả phòng và yêu cầu hỗ trợ bảo trì. Ứng dụng sẽ hiện thông báo "Bạn chưa ở KTX" kèm nút Đăng ký KTX.

Điều 6. Hồ sơ lưu trú

Hồ sơ lưu trú cho biết sinh viên đang ở tòa nào, tầng nào, phòng nào, giường nào, ngày bắt đầu ở, ngày hết hạn ở và số ngày còn lại. Sinh viên xem hồ sơ lưu trú ở mục Hồ sơ lưu trú trên web hoặc trên trang chủ ứng dụng di động.

Hồ sơ lưu trú có ba loại mốc: "new" là lần vào ở mới sau khi đăng ký, "room_transfer" là chuyển sang phòng khác, "checkout" là đã trả phòng và rời KTX.

Khi chuyển phòng hoàn tất, hồ sơ lưu trú hiển thị cả vị trí mới và vị trí cũ. Khi trả phòng hoàn tất, hồ sơ lưu trú được đánh dấu đã trả phòng và sinh viên không còn là người đang ở KTX.

Điều 7. Trạng thái của sinh viên

Hồ sơ sinh viên có trạng thái: Đang nội trú (ACTIVE), Đã đặt chỗ (RESERVED) và Đã rời KTX (INACTIVE). Sau khi trả phòng và giường được giải phóng, sinh viên chuyển sang trạng thái Đã rời KTX.

Ngoài ra, sinh viên có tình trạng tài chính với KTX: Đã hoàn tất (CLEARED) hoặc Chưa hoàn tất công nợ (UNSETTLED). Sinh viên rời KTX mà còn nợ sẽ bị đánh dấu chưa hoàn tất công nợ và không được đăng ký lại KTX cho đến khi thanh toán hết.
