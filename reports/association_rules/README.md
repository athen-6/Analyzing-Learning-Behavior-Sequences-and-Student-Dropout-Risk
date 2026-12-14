# RQ2 · Luật kết hợp với nhãn Withdrawn

Trong bốn tuần đầu, luật **không có log VLE và không nộp bài → Withdrawn** có lift cao nhất trong các luật mục tiêu ở ngưỡng support 2%, confidence 30%. Có 3.743 lượt mang nhãn Withdrawn trong 4.616 lượt thỏa vế trái. Support là 3.743/32.593, confidence là 3.743/4.616 và lift là tỷ số giữa confidence và tỷ lệ Withdrawn chung 10.156/32.593.

Đến ngày 28, nhiều người đã rút trước đó. Khi tính lại cùng điều kiện cho 27.434 lượt đủ điều kiện dự báo, chỉ 246 trong 1.098 lượt thỏa vế trái có nhãn Withdrawn. Mức nền lúc này là 5.025/27.434. Lift giảm từ khoảng 2,602 xuống 1,223 và confidence xuống dưới ngưỡng khai phá. Đây là phép kiểm tra lại trên một tập con có chồng lấp, không phải kiểm định trên dữ liệu độc lập.

Dùng riêng điều kiện không có log VLE cho 260 lượt Withdrawn trên 1.186 lượt đủ điều kiện thỏa luật. Kết hợp thêm việc chưa nộp bài làm tỷ lệ nhỉnh hơn nhưng giảm số trường hợp nhận diện được. Cần xem lịch giao bài và tình trạng truy cập trước khi liên hệ hỗ trợ. Sự vắng mặt trong nhật ký không chứng minh nguyên nhân rút học.

## So sánh thuật toán

Cùng 32.593 giao dịch cho mỗi phạm vi. Dùng cùng mã hóa nhị phân, support tối thiểu 2%, 5%, 10%, confidence từ 30%. Tập phổ biến có tối đa 4 mục, nên vế trái của mỗi luật có tối đa 3 mục. Apriori bật `low_memory` để giảm bộ nhớ tạm. Mỗi cấu hình chạy 3 lần. Thời gian khai phá tách khỏi tổng thời gian gồm cả sinh và chuẩn hóa bảng luật, không tính đọc tệp, mã hóa, đối chiếu và ghi kết quả.

Ở ngưỡng 2%, hai thuật toán cùng cho 2.932 tập và 16.212 luật trong bốn tuần đầu, 6.537 tập và 43.207 luật toàn kỳ. Trong đó có 15 và 27 luật có vế phải duy nhất là Withdrawn. Ở bốn tuần đầu, chỉ 8 trong 15 luật có lift trên 1. Thỏa ngưỡng confidence 30% chưa đảm bảo tỷ lệ bỏ học cao hơn mức nền.

FP-Growth có trung vị tổng thời gian thấp hơn ở ba ngưỡng toàn kỳ. Ở bốn tuần đầu, Apriori nhanh hơn tại 5% và 10% trong lần thử trên máy này. Bảng đối chiếu kiểm tra cả tập mục, vế luật, support, confidence và lift với sai số số thực rất nhỏ.

## Đọc kết quả

[Bảng so sánh](benchmark.csv) · [Từng lần đo](timings.csv) · [Luật bỏ học bốn tuần](withdrawn_4w.csv) · [Luật bỏ học toàn kỳ](withdrawn_full.csv)

Các tệp `sets_*.csv` và `rules_*.csv` lưu kết quả chung của hai thuật toán tại ngưỡng 2%. Có thể lọc theo support để xem ngưỡng cao hơn. Số luật tổng tính mọi hướng sinh luật hợp lệ. Bảng `withdrawn_*.csv` chỉ giữ vế phải `result=Withdrawn` và không cho nhãn vào vế trái. Các cột `eligible_*` tính lại đúng luật đó trên tập đủ điều kiện. Không áp ngưỡng khai phá lần thứ hai cho các cột này. Ngay cả khi lọc theo cờ đủ điều kiện, hành vi toàn kỳ vẫn chứa dữ liệu tương lai và chỉ dùng mô tả hồi cứu.

Chạy `python -m association_rules.run` và `python -m association_rules.plots` tại thư mục gốc.
