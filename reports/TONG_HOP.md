# Hành vi học tập và nguy cơ bỏ học trên OULAD

Trong bốn tuần đầu, nếu một sinh viên chưa nộp bài và cũng chưa có lượt truy cập nào, liệu có thể dựa vào đó để dự báo bỏ học?

Kết quả phụ thuộc nhiều vào thời điểm xét. Trong 4.616 lượt học thỏa cả hai điều kiện, có 3.743 lượt mang nhãn bỏ học. Nhưng một số sinh viên đã rút từ trước. Khi chỉ xét những người còn học và đủ thông tin ở đầu tuần 5, con số còn 246 trên 1.098 lượt. Tỷ lệ giảm từ 81,09% xuống 22,40%.

## Nhóm đã đếm như thế nào?

Một sinh viên có thể học nhiều môn hoặc đăng ký lại. Vì vậy, nhóm tính theo từng lần đăng ký một môn trong một đợt mở lớp. Bảy tệp CSV có 28.785 sinh viên, 32.593 lượt học và 10.655.280 dòng nhật ký.

- Nhật ký có 787.170 dòng lặp lại sau lần xuất hiện đầu tiên. Do không có mã sự kiện để biết dòng nào bị ghi trùng do lỗi, nhóm giữ nguyên khi cộng 39.605.099 lượt nhấp.
- Dấu `?` và ô trống được giữ ở dạng khuyết. Nhóm chỉ ghi số 0 cho biến đếm khi không có hoạt động tương ứng. Các điểm bị thiếu vẫn để trống. Kết quả bảo lưu không được tính là một lần nộp bài mới.
- Để dự báo từ ngày 28, nhóm sử dụng hoạt động ngày 0–27. Lượt học đã rút, đăng ký muộn hoặc chưa rõ ngày đăng ký vẫn có trong dữ liệu nhưng không dùng để đánh giá mô hình. Nhóm cũng tách riêng 93 lượt Withdrawn thiếu ngày rút và 9 lượt Fail có ngày rút.
- Có 27.434 lượt đủ điều kiện, trong đó 5.025 lượt có kết quả cuối kỳ là Withdrawn. Fail vẫn là một kết quả riêng và không được coi là bỏ học.

## Vy · Thứ tự truy cập có gì khác nhau?

Vy thử PrefixSpan và SPADE trên cùng 32.593 lượt học. Trong một ngày có thể có nhiều hoạt động nhưng dữ liệu không ghi giờ. Vì vậy, hai loại tài nguyên được xem cùng ngày nằm trong một tập. Mỗi mẫu có tối đa ba mục và được tính một lần cho mỗi lượt học chứa mẫu đó.

| Support tối thiểu | Số mẫu của mỗi thuật toán | Mẫu gồm ba mục | PrefixSpan (giây) | SPADE (giây) |
| --- | ---: | ---: | ---: | ---: |
| 10% | 2.916 | 2.690 | 4,153 | 7,366 |
| 20% | 1.466 | 1.328 | 3,036 | 4,239 |
| 30% | 947 | 843 | 2,431 | 3,311 |

Hai thuật toán tìm được cùng các mẫu và cùng những lượt học chứa từng mẫu. Thời gian trong bảng là trung vị ba lần chạy ban đầu, gồm thời gian lập chỉ mục riêng của mỗi thuật toán. PrefixSpan nhanh hơn ở cả ba ngưỡng trong lần thử này.

Chuỗi vào diễn đàn rồi xem tài nguyên vào một ngày sau xuất hiện ở 4.590/10.156 lượt Withdrawn và 14.811/15.385 lượt Pass hoặc Distinction. Đổi thứ tự hai hoạt động thì mức chênh vẫn lớn. Nhóm Withdrawn có trung vị 7 ngày hoạt động, còn nhóm Pass có 78 ngày. Người rút sớm có ít cơ hội tạo thành chuỗi dài nên khó tách riêng ảnh hưởng của thứ tự truy cập.

![So sánh tần suất các chuỗi hai ngày](../figures/sequence_mining/comparison.png)

## Thư · Luật nào liên quan đến bỏ học?

Tuần 3 có nhiều lượt nhấp nhất, với 2.307.080 lượt. Trên toàn kỳ, diễn đàn có nhiều dòng nhật ký nhất nhưng tài liệu oucontent lại đứng đầu về lượt nhấp. Lý do là một dòng có thể ghi nhiều lần nhấp.

Thư chạy Apriori và FP-Growth ở các ngưỡng support 2%, 5% và 10%, giữ confidence tối thiểu 30% và tối đa ba mục ở vế trái. Hai thuật toán cho cùng tập phổ biến, luật và chỉ số ở cả sáu cấu hình. Tại ngưỡng 2%, có 15 luật hướng đến Withdrawn trong bốn tuần đầu và 27 luật toàn kỳ.

Điều kiện chưa nộp bài và chưa có lượt truy cập đứng đầu về lift trong bốn tuần đầu. Khi tính lại ở đầu tuần 5 như ví dụ mở đầu, lift giảm từ 2,602 xuống 1,223. Vì thế, nếu muốn hỏi thăm người còn đang học, nhóm sẽ xem thêm lịch giao bài và tình trạng truy cập trước khi gửi nhắc nhở.

![Tỷ lệ bỏ học khi thay đổi nhóm quan sát](../figures/association_rules/withdrawn.png)

## Ngọc · Mô hình bỏ sót bao nhiêu trường hợp?

Ngọc dùng 14 biến đếm, chia 21.947 lượt để huấn luyện và 5.487 lượt để kiểm tra. Mỗi sinh viên chỉ có mặt ở một tập. Cả hai mô hình đều dùng ngưỡng mặc định.

| Mô hình | Precision | Recall | F1 | Phát hiện | Bỏ sót | Báo nhầm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0* | 0 | 0 | 0 | 1.005 | 0 |
| Gaussian Naive Bayes | 0,2091 | 0,4915 | 0,2934 | 494 | 511 | 1.868 |

\* Cây quyết định không dự đoán trường hợp bỏ học nào nên precision không xác định. Code quy ước hiển thị 0. Với Naive Bayes, chỉ 494 trong 2.362 cảnh báo là đúng. Cả hai mô hình đều còn hạn chế nếu dùng để chọn người cần liên hệ.

![Ma trận nhầm lẫn ở ngưỡng mặc định](../figures/classification/confusion.png)

## Ngọc · Nhóm nào có nhiều người bỏ học hơn?

Ngọc chạy K-Means trên toàn bộ 27.434 lượt đủ điều kiện, lấy log(1 + x) rồi chuẩn hóa từng đặc trưng. Trong các giá trị k từ 2 đến 8, k = 2 có Silhouette cao nhất, khoảng 0,375. Sau khi chọn số cụm, nhóm mới đối chiếu nhãn kết quả.

| Cụm | Lượt học | Trung vị số ngày hoạt động | Trung vị số lần nhấp | Bỏ học | Tỷ lệ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.342 | 3 | 39 | 2.019 | 21,61% |
| 2 | 18.092 | 13 | 290 | 3.006 | 16,62% |

Cụm 1 có tỷ lệ bỏ học cao hơn gần 5 điểm phần trăm. Tuy nhiên, cụm 2 có nhiều lượt học gần gấp đôi nên số trường hợp bỏ học lại lớn hơn. Nếu chỉ liên hệ cụm 1, nhóm sẽ bỏ qua 3.006 lượt bỏ học ở cụm 2.

Nhóm đề xuất giữ kênh hỗ trợ chung cho cả lớp và chủ động hỏi những người ít truy cập xem họ có gặp vấn đề gì khi học trên hệ thống. Trước khi dùng mô hình ở kỳ sau, cần đánh giá trên một đợt học mới và theo dõi cả số trường hợp bị bỏ sót lẫn số cảnh báo nhầm.

[Bảng kết quả gốc và thông số từng lần chạy](Ket_qua_OULAD.xlsx)
