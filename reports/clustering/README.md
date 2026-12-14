# RQ4 · Hai nhóm hành vi trong bốn tuần đầu

**K-Means với k = 2 có Silhouette cao nhất trong dải 2–8**, đạt 0,375186 khi tính trên toàn bộ 27.434 lượt học đủ điều kiện. Đây là lựa chọn tốt nhất trong phạm vi đã thử. Điểm số cho thấy hai nhóm vẫn có thể chồng lấp.

## Phương pháp

Dùng cùng 14 biến đếm như RQ3 nhưng phân cụm độc lập trên cả tập đủ điều kiện. Biến đổi log(1 + x) để giảm tác động của chênh lệch thang đo và giữ số 0, sau đó chuẩn hóa từng cột. Không cắt các giá trị lớn. Dữ liệu chuẩn hóa này chỉ dùng để phân cụm, không được dùng để huấn luyện bộ phân lớp.

Mỗi k khởi tạo 10 lần với hạt giống 42. Dùng khoảng cách Euclid, chọn điểm Silhouette trung bình cao nhất. Tổng bình phương khoảng cách trong cụm giảm từ 221.015,33 ở k = 2 còn 172.476,98 ở k = 3 nhưng Silhouette cũng giảm từ 0,3752 còn 0,2863. Không có cơ sở chọn thêm cụm chỉ vì tổng bình phương giảm. Chỉ ghép nhãn Withdrawn sau khi đã chọn k.

| Cụm | Lượt học | Trung vị lượt nhấp | Trung vị ngày hoạt động | Trung vị bài nộp | Withdrawn | Tỷ lệ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.342 | 39 | 3 | 0 | 2.019 | 21,61% |
| 2 | 18.092 | 290 | 13 | 1 | 3.006 | 16,62% |

Số thứ tự cụm dựa trên trung vị lượt nhấp từ thấp đến cao. Các thống kê mô tả trong bảng dùng giá trị gốc. Chênh lệch tỷ lệ khoảng 5,00 điểm phần trăm, trong khi cụm 2 có tới 3.006 trường hợp bỏ học do quy mô lớn hơn. Nếu chỉ hỗ trợ cụm 1, phần lớn lượt bỏ học sẽ nằm ngoài phạm vi hỗ trợ. Cần duy trì kênh trợ giúp cho cả hai nhóm.

Các đặc trưng tổng và theo tuần có liên hệ chặt, nên khoảng cách có thể phản ánh mạnh cường độ hoạt động. Kết quả mô tả hành vi của lượt học, không đồng nghĩa với năng lực hay động cơ của từng sinh viên.

[Chỉ số từng k](scores.csv) · [Đặc điểm cụm](profiles.csv) · [Trung bình từng biến](feature_means.csv)

Chạy `python -m clustering.run` và `python -m clustering.plots`. Tệp gán cụm cho từng lượt chỉ lưu tại máy.
