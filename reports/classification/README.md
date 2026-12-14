# RQ3 · Dự báo từ đầu ngày 28

**Ở ngưỡng mặc định, Decision Tree không phát cảnh báo nào.** Gaussian Naive Bayes phát hiện 494 trong 1.005 lượt bỏ học, bỏ sót 511 lượt và báo nhầm 1.868 lượt. Trong 2.362 cảnh báo, khoảng một phần năm khớp nhãn Withdrawn. Cả hai kết quả đều chưa đủ cơ sở để tự động kết luận sinh viên nào sẽ rút học.

## Dữ liệu và đánh giá

Đơn vị dự báo là lượt học còn đủ điều kiện ở cuối ngày 27. Dùng nguyên 14 đặc trưng đếm trong ngày 0–27. Loại mã sinh viên, mã môn, đợt học, ngày rút, nhãn và cờ chọn mẫu khỏi đầu vào. Lớp dương là Withdrawn. Lớp còn lại gồm Pass, Distinction và Fail.

Dùng lần chia đầu của StratifiedGroupKFold với 5 phần, xáo trộn và hạt giống 42 để giữ riêng khoảng 20% dữ liệu. Đây là một phép chia, không phải kết quả trung bình kiểm định chéo. Có 19.811 sinh viên trong tập huấn luyện và 4.947 trong tập kiểm tra. Không trùng mã sinh viên giữa hai tập.

| Tập | Lượt học | Withdrawn | Còn lại |
| --- | ---: | ---: | ---: |
| Huấn luyện | 21.947 | 4.020 | 17.927 |
| Kiểm tra | 5.487 | 1.005 | 4.482 |

Decision Tree giới hạn độ sâu 5 và tối thiểu 50 lượt học ở mỗi lá để hạn chế các nhánh quá nhỏ. Gaussian Naive Bayes sử dụng xác suất tiên nghiệm học từ tập huấn luyện. Hai mô hình cùng dùng `predict` mặc định, không lấy mẫu lại, không thay đổi trọng số lớp và không tìm ngưỡng khác.

| Mô hình | Precision | Recall | F1 | Đúng âm | Dương giả | Âm giả | Đúng dương |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision Tree | 0* | 0 | 0 | 4.482 | 0 | 1.005 | 0 |
| Gaussian Naive Bayes | 0,2091 | 0,4915 | 0,2934 | 2.614 | 1.868 | 511 | 494 |

\* Decision Tree có 0 dự đoán dương nên precision là 0/0, không xác định. Bảng và biểu đồ dùng quy ước `zero_division=0`. Điểm dự báo lớn nhất của cây trên tập kiểm tra khoảng 0,4197, thấp hơn mốc 0,5. Vì vậy, dù dự đoán đúng toàn bộ lớp âm, cây không phát hiện trường hợp dương nào.

Naive Bayes có recall cao hơn cây nhưng có nhiều cảnh báo sai. Mức nền của tập kiểm tra là 1.005/5.487. Precision 494/2.362 chỉ cao hơn mức nền một khoảng nhỏ. Tổng lượt nhấp bốn tuần là tổng của bốn biến theo tuần, tương tự đối với số ngày hoạt động. Các biến vì thế phụ thuộc nhau, hạn chế giả định độc lập có điều kiện của Naive Bayes. Phép chia hiện tại chưa đánh giá khả năng áp dụng sang đợt học tương lai.

[Phân bố tập](split.csv) · [Chỉ số gốc và thời gian huấn luyện](metrics.csv)

Chạy `python -m classification.run`, sau đó `python -m classification.plots`. Tệp phân chia, dự đoán và hai mô hình được ghi trong `data/analysis/ngoc/` và không đưa vào Git. Không dùng xác suất thô như mức rủi ro cá nhân đã được hiệu chỉnh.
