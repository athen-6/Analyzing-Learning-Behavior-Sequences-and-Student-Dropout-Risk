# RQ1 · Chuỗi tương tác của hai nhóm kết quả

Trong các mẫu gồm hai mục ở hai ngày khác nhau, **forumng → resource** có chênh lệch support lớn nhất. Có 4.590/10.156 lượt học Withdrawn và 14.811/15.385 lượt Pass hoặc Distinction chứa mẫu này. Mẫu ngược lại cũng lệch nhiều, với 4.711 và 14.711 lượt tương ứng. Kết quả gợi ý khác biệt về mức duy trì hoạt động. Chưa đủ căn cứ để nói thứ tự truy cập diễn đàn và tài nguyên làm thay đổi kết quả học.

Nhóm Withdrawn có 2.988 chuỗi rỗng, trong khi hai nhóm đạt có tổng cộng 3. Trung vị số ngày hoạt động là 7 ở Withdrawn, 78 ở Pass và 103 ở Distinction. Thời gian quan sát ngắn hơn làm giảm cơ hội xuất hiện chuỗi nhiều ngày. Do đó, phép so sánh này mô tả toàn kỳ và không được dùng làm dự báo tại ngày 28.

## Thiết kế thí nghiệm

- Cả hai thuật toán dùng 32.593 lượt học, gồm cả Fail và chuỗi rỗng. So sánh nhóm chỉ xét Withdrawn với Pass/Distinction. Support nhóm tính trên **tất cả** lượt học của nhóm, gồm cả lượt không có nhật ký.
- Các mẫu có từ 1 đến 3 mục. Dấu `+` chỉ các mục thuộc cùng một ngày. Mũi tên chỉ thứ tự ngày tăng nghiêm ngặt, không yêu cầu liên tiếp. Một mẫu có thể khớp nhiều lần nhưng chỉ tính một lần trong mỗi lượt học.
- Hai thuật toán được viết bằng Python và NumPy cho chuỗi tập hợp. PrefixSpan lưu vị trí chiếu sau tiền tố và mở rộng trong cùng ngày hoặc sang ngày sau. SPADE lưu vị trí kết thúc theo lượt học dưới dạng bit, nối các mẫu có chung tiền tố theo thời gian hoặc trong cùng ngày.
- So sánh trực tiếp các tập lượt học khớp từng mẫu trước khi xuất kết quả. Chạy ba lần ở mỗi ngưỡng, đổi thứ tự chạy ở lần thứ hai. Đo từ khi vào hàm khai phá đến khi trả về tập mẫu và các lượt khớp, gồm bước tạo chỉ mục riêng. Không tính đọc Parquet, mã hóa chung, ghi tệp hoặc vẽ hình.

## Kết quả và cách kiểm tra

Cả hai thuật toán tìm được 2.916, 1.466 và 947 mẫu ở các ngưỡng 10%, 20% và 30%. Khi ngưỡng tăng từ 10% lên 30%, số mẫu ba mục giảm từ 2.690 xuống 843. Độ dài lớn nhất bằng giới hạn đã đặt ở cả ba ngưỡng. PrefixSpan có trung vị thời gian thấp hơn ở cả ba ngưỡng trên máy thử nghiệm. Không suy rộng thứ hạng tốc độ sang cách cài đặt khác.

[Bảng so sánh](benchmark.csv) · [Từng lần đo](timings.csv) · [Nhóm kết quả](groups.csv) · [Từng mẫu](patterns.csv)

Bảng mẫu lưu tất cả các mẫu đạt ngưỡng 10%. Lọc `count >= 6519` hoặc `count >= 9778` để tái lập hai ngưỡng còn lại. Biểu đồ chỉ hiển thị bảy chênh lệch lớn nhất trong các mẫu hai mục ở hai ngày. Mọi mẫu đều có trong bảng kèm số lượt khớp. Kết quả nhóm không bao gồm các mẫu chỉ phổ biến nội bộ nhưng có support toàn bộ dưới 10%.

Chạy `python -m unittest sequence_mining.test_algorithms`, `python -m sequence_mining.run` và `python -m sequence_mining.plots` từ thư mục dự án. Kiểm thử nhỏ dùng phép liệt kê trực tiếp, không tham gia số liệu OULAD.
