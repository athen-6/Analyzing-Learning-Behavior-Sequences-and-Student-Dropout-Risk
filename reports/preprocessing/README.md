# Tiền xử lý dữ liệu OULAD

Bảy CSV gốc có **32.593 lượt học của 28.785 sinh viên** trong 22 lớp. Mỗi bảng đầu vào của Vy, Thư và Ngọc giữ đủ 32.593 lượt học. Trong đó **27.434 lượt** đủ điều kiện cho đánh giá dự báo từ ngày 28. Những lượt còn lại vẫn có trong dữ liệu để đối chiếu.

[Notebook kiểm tra](../../notebooks/00_tien_xu_ly.ipynb) · [Tệp nguồn và mã SHA-256](sources.csv) · [Kiểm tra tự động](checks.csv) · [Thống kê từng lớp](classes.csv)

## 1. Đơn vị quan sát và ghép bảng

Một lượt học có ba khóa `code_module`, `code_presentation` và `id_student`. Một sinh viên có thể học nhiều môn hoặc nhiều đợt. Luôn ghép theo đủ ba khóa vì thứ tự dòng giữa các tệp có thể khác nhau.

- Ghép thông tin sinh viên và đăng ký theo quan hệ một đối một. Thêm thời lượng lớp từ `courses` theo mã môn và đợt.
- Ghép bài nộp với bài đánh giá theo `id_assessment`. Trong bảng bài nộp, `due_date` là hạn nộp gốc, còn `date_submitted` là ngày thực nộp.
- Chia nhật ký theo môn và đợt mở lớp. Trong từng lớp mới đối chiếu `id_site` với loại tài nguyên và `id_student` với danh sách lượt học.
- Kiểm tra mã SHA-256 của 7 CSV trước và sau khi xử lý. Các số liệu dưới đây được tính từ CSV, kể cả khi phần mô tả đi kèm bộ dữ liệu ghi tổng khác.

| Chỉ tiêu đối chiếu | Toàn bộ nhật ký | Ngày 0–27 |
| --- | ---: | ---: |
| Dòng nhật ký | 10.655.280 | 2.112.323 |
| Lượt nhấp theo tổng `sum_click` | 39.605.099 | 7.781.403 |
| Lượt học không có nhật ký VLE trong phạm vi xét | 3.365 | 4.707 |

Có 787.170 dòng lặp lại toàn bộ các trường sau lần xuất hiện đầu tiên. Nguồn không có mã sự kiện để xác nhận đây là lỗi ghi trùng. Chương trình giữ đóng góp của từng dòng khi đếm bản ghi và cộng lượt nhấp. Chỉ gộp loại tài nguyên khi tạo tập hợp hoặc đếm số loại khác nhau. Không cắt ngoại lệ, giới hạn lượt nhấp hay thay đổi nhãn.

## 2. Giá trị khuyết và trường hợp đặc biệt

Bộ đọc ánh xạ ký hiệu `?` và ô rỗng sang giá trị khuyết. [Thống kê theo cột](missing.csv) bao gồm cả các cột có số ô khuyết bằng 0.

| Trường | Số ô khuyết | Cách sử dụng |
| --- | ---: | --- |
| `studentInfo.imd_band` | 1.111 | Giữ khuyết, không suy diễn nhóm kinh tế xã hội |
| `studentRegistration.date_registration` | 45 | Chưa xác định được thời điểm bắt đầu, đánh dấu riêng |
| `studentRegistration.date_unregistration` | 22.521 | Đối chiếu nhãn kết quả, không thay bằng ngày 0 hay ngày cuối kỳ |
| `assessments.date` | 11 | Giữ khuyết, dùng ngày thực nộp khi đếm hoạt động |
| `studentAssessment.score` | 173 | Giữ khuyết, không biến điểm chưa có thành điểm 0 |
| `vle.week_from` và `vle.week_to` | 5.243 mỗi cột | Giữ khuyết, tính tuần từ ngày tương tác thực tế |

Bảng bài nộp giữ đủ 173.912 dòng. Có 1.909 dòng `is_banked = 1` là kết quả bảo lưu. Chỉ dùng `is_banked = 0` khi tính hành vi nộp bài trong đợt hiện tại. Không dùng điểm để dự báo vì ngày công bố điểm không có trong dữ liệu.

## 3. Dữ liệu cho từng phần

Tất cả đường dẫn dưới đây tính từ thư mục gốc của dự án. Bảng Parquet nén Zstandard chỉ lưu tại máy. Các bảng tổng hợp không thay thế nhật ký thô.

### Vy · RQ1

`data/analysis/vy/sequences.parquet` chứa ba danh sách cùng chiều dài cho từng lượt học.

| Trường | Nội dung |
| --- | --- |
| `days` | Ngày có tương tác, xếp tăng dần, kể cả ngày âm |
| `sequence` | Mỗi ngày là một tập các loại tài nguyên có tương tác |
| `daily_clicks` | Tổng lượt nhấp trong ngày tương ứng |

Giữ cả 688.988 dòng trước ngày khai giảng trong phạm vi toàn nhật ký. Mỗi tập trong ngày được lưu theo thứ tự chữ cái để kết quả ổn định. Dữ liệu không có mốc giờ nên không suy diễn thứ tự hành vi trong ngày. Khi khai phá, cần giữ ranh giới giữa các ngày. Lượt học không có log có chuỗi rỗng. `active_days` và `total_clicks` là hai tổng kiểm tra. Bốn nhãn kết quả đều được giữ nguyên.

### Thư · EDA và RQ2

`data/clean/` lưu thông tin lượt học (`enrolments`), tài nguyên (`resources`), bài đánh giá (`assessments`) và bài nộp (`submissions`). Hai bảng hỗ trợ EDA là `weekly_activity.parquet` và `activity_totals.parquet`.

- Tuần tính bằng `date // 7 + 1`. Tuần 1 gồm ngày 0–6. Tuần 0 và tuần âm thuộc giai đoạn trước khai giảng. Bảng tuần chỉ có tuần phát sinh sự kiện. Khi tính trung bình trên mọi lượt học phải bổ sung lượt không hoạt động vào mẫu số phù hợp.
- Bảng tài nguyên tổng hợp theo từng lớp và loại. Cột `students` đếm sinh viên khác nhau trong từng nhóm. Không cộng các nhóm để suy ra số sinh viên duy nhất toàn bộ dữ liệu.

`data/analysis/thu/transactions_full.parquet` dùng toàn nhật ký. `transactions_4w.parquet` giới hạn hành vi trong ngày 0–27. Mỗi giao dịch lưu một lần cho mỗi loại tài nguyên (`vle=`) và loại bài đã nộp (`submit=`). Hai mục `no_vle`, `no_submission` biểu thị không có bản ghi tương ứng trong cửa sổ. Điều này có thể liên quan đến lịch học hoặc lịch giao bài.

Mỗi giao dịch chứa đúng một mục `result=` lấy từ nhãn gốc. Khi phân tích nguy cơ, chỉ dùng `result=Withdrawn` làm vế phải và loại mọi mục kết quả khỏi vế trái. Giao dịch toàn kỳ chỉ phù hợp để mô tả hồi cứu. Bảng 4 tuần vẫn chứa người đã rút sớm. Nếu phân tích cảnh báo tại ngày 28, cần ghép cờ `eligible` trước khi tính luật.

### Ngọc · RQ3 và RQ4

`data/analysis/ngoc/features_4w.parquet` lưu ba khóa và **14 biến đếm** từ ngày 0 đến hết ngày 27. Chỉ gán 0 khi không ghi nhận sự kiện tương ứng. Một lượt học thiếu nhật ký không nhất thiết đồng nghĩa với sinh viên không học.

| Cột | Định nghĩa |
| --- | --- |
| `clicks_4w`, `days_4w` | Tổng số lần nhấp, số ngày có hoạt động |
| `sites_4w`, `types_4w` | Số tài nguyên và số loại tài nguyên khác nhau |
| `clicks_w1` đến `clicks_w4` | Số lượt nhấp ở các ngày 0–6, 7–13, 14–20, 21–27 |
| `days_w1` đến `days_w4` | Số ngày hoạt động theo bốn tuần tương ứng |
| `submissions_4w`, `submission_days_4w` | Số bài đánh giá khác nhau đã nộp và số ngày có nộp bài |

`data/analysis/ngoc/cohort_4w.parquet` lưu nhãn gốc, nhãn nhị phân `withdrawn` và các cờ kiểm tra. Chỉ `Withdrawn` nhận giá trị 1. Ghép bằng ba khóa và chọn `eligible = True` cho đánh giá chính. Mã sinh viên, mã lớp, kết quả, ngày rút và các cờ không phải biến đầu vào. Không sử dụng nhãn để phân cụm.

[Phân nhóm theo lý do ưu tiên](cohort.csv) giữ mỗi lượt học đúng một lần. Các cờ riêng có thể đồng thời đúng.

| `status` theo thứ tự ưu tiên | Lượt học | Ý nghĩa |
| --- | ---: | --- |
| `withdrawn_no_date` | 93 | Nhãn bỏ học nhưng chưa xác định được ngày rút |
| `date_label_conflict` | 9 | Có ngày rút nhưng nhãn là Fail |
| `unknown_registration` | 45 | Thiếu ngày đăng ký |
| `late_registration` | 18 | Đăng ký từ ngày 28 trở đi |
| `left_before_day28` | 4.994 | Rút trước ngày 28 và chưa thuộc nhóm nào ở trên |
| `eligible` | 27.434 | Đăng ký muộn nhất ngày 27, còn theo học tại mốc dự báo và không vướng hai trường hợp nhãn cần kiểm tra |

Tổng cộng 5.040 lượt có ngày rút trước ngày 28. Trong số đó, 38 lượt thiếu ngày đăng ký và 8 lượt có nhãn mâu thuẫn đã được tính ở nhóm ưu tiên cao hơn. Vì vậy dòng `left_before_day28` trong bảng là 4.994. Tập đủ điều kiện gồm 5.025 lượt mang nhãn `Withdrawn`. Các kết quả dự báo sau này chỉ áp dụng cho phạm vi đã chọn.

## 4. Kiểm tra lại

Chạy `python -m preprocessing.run` từ thư mục gốc bằng môi trường dự án. Mỗi lần chạy cập nhật năm tệp CSV tổng hợp trong thư mục này. Đối chiếu [28 kiểm tra](checks.csv), đặc biệt là số lượt học, bộ khóa, nhãn gốc, tổng lượt nhấp và số giao dịch sai cấu trúc. Các phép so sánh logic dùng 1 cho đúng và 0 cho sai. Nếu dữ liệu nguồn thay đổi, cần cập nhật phần diễn giải này theo bảng kiểm tra mới.
