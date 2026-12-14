# Tổng hợp kết quả thực nghiệm OULAD

**Tín hiệu ít hoạt động có liên hệ với bỏ học, nhưng khả năng cảnh báo từ ngày 28 còn hạn chế.** Trên 5.487 lượt học kiểm tra, Decision Tree không cảnh báo lượt nào. Gaussian Naive Bayes phát hiện 494 trong 1.005 lượt bỏ học và báo nhầm 1.868 lượt. Vì vậy, nếu thử nghiệm hỗ trợ học tập, nên dùng tín hiệu hoạt động để gợi ý hỏi thăm và kiểm tra khó khăn, không tự động gán nhãn cho người học.

## Phạm vi so sánh

Có 32.593 lượt học của 28.785 sinh viên trên 22 lớp. Mỗi lượt học gắn với một sinh viên, một môn và một đợt mở lớp. Trong đó, 10.156 lượt có nhãn Withdrawn. Kết quả theo lượt học không phải tỷ lệ sinh viên duy nhất bỏ học.

| Mục tiêu | Số lượt học | Cửa sổ dữ liệu |
| --- | ---: | --- |
| Mô tả chung, khai phá chuỗi và luật | 32.593 | Toàn bộ nhật ký, gồm cả ngày âm |
| Khai phá luật bốn tuần đầu | 32.593 | Ngày 0–27, vẫn có người rút sớm |
| Phân cụm và đánh giá dự báo sớm | 27.434 | Đã đăng ký và còn theo học hết ngày 27, đủ thông tin để xác định tình trạng |
| Kiểm tra hai bộ phân lớp | 5.487 | Tập giữ riêng theo sinh viên trong 27.434 lượt đủ điều kiện |

Giữ 102 trường hợp thiếu ngày rút hoặc mâu thuẫn với nhãn trong bảng gốc và đánh dấu riêng. Tất cả chỉ số được tính từ dữ liệu. Số thập phân trong phần diễn giải và hình được làm tròn để dễ đọc. Các CSV lưu giá trị chương trình xuất ra.

## Vy · RQ1

Hai thuật toán trả về **cùng tập mẫu và cùng các lượt học khớp với từng mẫu**. Mẫu được giới hạn ở ba mục, có thể gồm nhiều tài nguyên trong một ngày. Thời gian là trung vị ba lần chạy trên cùng máy.

| Support tối thiểu | Mẫu phổ biến | Mẫu có 3 mục | Độ dài trung bình theo mục | PrefixSpan (giây) | SPADE (giây) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | 2.916 | 2.690 | 2,918 | 4,153 | 7,366 |
| 20% | 1.466 | 1.328 | 2,899 | 3,036 | 4,239 |
| 30% | 947 | 843 | 2,881 | 2,431 | 3,311 |

Chuỗi truy cập diễn đàn rồi tới tài nguyên vào một ngày sau xuất hiện trong 4.590/10.156 lượt Withdrawn và 14.811/15.385 lượt Pass hoặc Distinction. Thứ tự ngược cũng có chênh lệch lớn. Nhóm Withdrawn có trung vị 7 ngày hoạt động, trong khi Pass có 78 và Distinction có 103. Cơ hội quan sát khác nhau là một lý do cần thận trọng khi diễn giải.

![Support của các mẫu hai ngày theo nhóm học tập](../figures/sequence_mining/comparison.png)

[Phương pháp và số liệu chuỗi](sequence_mining/README.md)

## Thư · EDA và RQ2

Tuần 3 có tổng lượt nhấp cao nhất, với 2.307.080 lượt. Tài nguyên oucontent chiếm 11.206.803 trong 39.605.099 lượt nhấp toàn nhật ký. Tần suất tương tác không phản ánh trực tiếp thời gian học hay mức độ hiểu bài.

Apriori và FP-Growth cho cùng tập phổ biến và luật ở cả sáu cấu hình. Ngưỡng confidence là 30%, vế trái tối đa ba mục. Tại support 2%, bốn tuần đầu có 2.932 tập phổ biến và 15 luật hướng tới Withdrawn. Toàn kỳ có 6.537 tập và 27 luật tương ứng.

**Cùng điều kiện không có log VLE và không nộp bài ở ngày 0–27 cho kết quả rất khác khi đổi đối tượng.**

| Nhóm quan sát | Số thỏa điều kiện | Số Withdrawn trong đó | Support | Confidence | Lift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tất cả lượt học | 4.616 | 3.743 | 11,48% | 81,09% | 2,602 |
| Đủ điều kiện ngày 28 | 1.098 | 246 | 0,90% | 22,40% | 1,223 |

Ở hàng thứ hai, cùng luật đã xuống dưới cả ngưỡng support và confidence ban đầu. Dùng con số 81,09% làm xác suất cảnh báo cho người còn theo học sẽ phóng đại tín hiệu. Điều kiện kiểm tra phải phù hợp với thời điểm can thiệp.

![Luật bốn tuần theo hai nhóm quan sát](../figures/association_rules/withdrawn.png)

[Thống kê chung](eda/README.md) · [Đối chiếu tập phổ biến và luật](association_rules/README.md)

## Ngọc · RQ3

Dùng 14 biến đếm, chia theo sinh viên và phân tầng theo nhãn, giữ 21.947 lượt để huấn luyện và 5.487 lượt để kiểm tra. Hai tập không có chung mã sinh viên. Chỉ báo cáo quyết định mặc định của mô hình.

| Mô hình | Precision | Recall | F1 | Phát hiện | Bỏ sót | Báo nhầm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0* | 0 | 0 | 0 | 1.005 | 0 |
| Gaussian Naive Bayes | 0,2091 | 0,4915 | 0,2934 | 494 | 511 | 1.868 |

\* Precision của cây không xác định vì không có dự đoán dương tính. Chương trình quy ước bằng 0. Với Naive Bayes, 494 trong 2.362 cảnh báo là đúng. Kết quả trên một phép chia chưa chứng minh mô hình sẽ hoạt động tương tự ở kỳ sau.

![Ma trận nhầm lẫn trên cùng tập kiểm tra](../figures/classification/confusion.png)

[Chi tiết đánh giá mô hình](classification/README.md)

## Ngọc · RQ4

K-Means có Silhouette lớn nhất bằng 0,375186 tại k = 2 trong dải 2–8. Tỷ lệ bỏ học ở cụm có trung vị 39 lượt nhấp là 2.019/9.342 (21,61%). Cụm có trung vị 290 lượt nhấp có tỷ lệ thấp hơn, 3.006/18.092 (16,62%), nhưng chứa nhiều trường hợp bỏ học hơn.

![Tỷ lệ bỏ học theo cụm](../figures/clustering/withdrawn.png)

[Chọn số cụm và mô tả từng nhóm](clustering/README.md)

## Thảo luận và khuyến nghị

1. **Xem xét lịch học trước khi liên hệ.** Nếu chưa thấy tương tác, cần kiểm tra lịch giao bài, quyền truy cập và khả năng học ngoài nền tảng. Tín hiệu vắng mặt có nhiều cách giải thích.
2. **Duy trì hỗ trợ cho cả hai cụm.** Chỉ liên hệ cụm ít hoạt động sẽ bỏ qua 3.006 trong 5.025 lượt bỏ học thuộc nhóm đủ điều kiện. Có thể cung cấp kênh hỏi đáp chung và chủ động hỏi thăm những người có dấu hiệu gián đoạn.
3. **Đánh giá trước khi áp dụng.** Nếu thử nghiệm, ghi nhận tỷ lệ liên hệ hữu ích, khối lượng cảnh báo sai và số lượt bỏ sót. Cần kiểm tra trên một đợt học mới trước khi cân nhắc dùng mô hình để phân bổ nguồn lực. Dữ liệu quan sát hiện có không chứng minh biện pháp hỗ trợ sẽ giảm bỏ học.

Các tệp kiểm tra dữ liệu và mô tả đối tượng được lưu trong [phần tiền xử lý](preprocessing/README.md).
