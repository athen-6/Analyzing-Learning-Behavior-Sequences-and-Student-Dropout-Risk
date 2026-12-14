# Phân tích chuỗi hành vi học tập và nguy cơ bỏ học

Nhóm dùng dữ liệu OULAD để xem sinh viên tương tác với tài liệu, diễn đàn và bài tập như thế nào. Đến đầu tuần thứ năm, những hoạt động này giúp nhận ra được bao nhiêu trường hợp có nguy cơ bỏ học?

## Xem bài

| Phần | Notebook | Mã Python |
| --- | --- | --- |
| Cả nhóm | [Kiểm tra và tiền xử lý](notebooks/00_tien_xu_ly.ipynb) | [main.py](main.py) và [cách ghép dữ liệu](preprocessing/oulad.py) |
| Vy | [Chuỗi hành vi](notebooks/vy/01_chuoi.ipynb) | [chuoi.py](notebooks/vy/chuoi.py) |
| Thư | [Khám phá dữ liệu và luật kết hợp](notebooks/thu/02_eda_va_luat.ipynb) | [luat.py](notebooks/thu/luat.py) |
| Ngọc | [Dự báo và phân cụm](notebooks/ngoc/03_du_bao_va_phan_cum.ipynb) | [du_bao.py](notebooks/ngoc/du_bao.py) |

Mở [bản tổng hợp](reports/TONG_HOP.md) để xem nhận xét chung. [Tệp Excel](reports/Ket_qua_OULAD.xlsx) lưu số liệu của lần chạy ban đầu. Trang đầu là mục lục, các trang sau chia theo tên thành viên. 11 hình PNG ở thư mục `figures/`.

## Chạy trên VS Code

Mở thư mục dự án, chọn kernel Python 3.13 rồi chạy lần lượt bốn notebook từ trên xuống. Nếu dùng máy đã cài môi trường ở ổ E, mở `OULAD.code-workspace` và chọn `E:\OULAD-venv\Scripts\python.exe`. Tệp workspace chỉ có trên máy đã thiết lập.

Trên Windows, tạo môi trường Python ở đường dẫn ngắn để tránh giới hạn độ dài đường dẫn khi cài các gói như NumPy. Mở PowerShell tại thư mục dự án rồi chạy:

```powershell
py -3.13 -m venv "$env:USERPROFILE\oulad-venv"
& "$env:USERPROFILE\oulad-venv\Scripts\python.exe" -m pip install -r requirements.txt
& "$env:USERPROFILE\oulad-venv\Scripts\python.exe" main.py
```

Trong VS Code, chọn interpreter `$env:USERPROFILE\oulad-venv\Scripts\python.exe` cho notebook. Đặt đủ 7 tệp CSV gốc vào `data/raw/` hoặc `data_raw/` trong thư mục dự án. Pipeline cũng nhận thư mục `data_raw/` cạnh project và thư mục `open+university+learning+analytics+dataset` cạnh project. Nếu muốn dùng thư mục khác, đặt biến môi trường `OULAD_RAW_DIR` trước khi mở VS Code. Không trộn các tệp từ nhiều bản OULAD.

Notebook đầu kiểm tra dữ liệu và tạo các bảng Parquet nếu chưa có. Đặt `tao_lai = True` khi cần thay thế dữ liệu đã xử lý. Có thể chạy `& "$env:USERPROFILE\oulad-venv\Scripts\python.exe" main.py --xu-ly` để tạo lại các bảng từ Terminal. Pipeline lưu báo cáo chất lượng tại `data/clean/quality_*.parquet` (danh sách nguồn, giá trị thiếu, thống kê từng lớp, tình trạng cohort và các kiểm tra hợp lệ).

Các bảng dùng chung được tạo theo từng lượt đăng ký môn học, khóa bởi `code_module`, `code_presentation`, `id_student`. PrefixSpan/SPADE dùng `data/analysis/vy/sequences.parquet`; Apriori/FP-Growth dùng hai bảng giao dịch `data/analysis/thu/transactions_4w.parquet` và `transactions_full.parquet`; Decision Tree, Naive Bayes và K-Means dùng `data/analysis/ngoc/features_4w.parquet` cùng `cohort_4w.parquet`. Mọi thành viên cần chạy notebook tiền xử lý trước khi chạy notebook phụ trách.

Ba notebook còn lại hiện bảng và hình ngay dưới ô code. Chạy lại không thay đổi tệp Excel, các hình PNG đã lưu hay hai mô hình trên máy. Thời gian đo trong notebook có thể khác thời gian trong Excel. Muốn kiểm tra riêng hai thuật toán chuỗi trên ví dụ nhỏ, chạy `python -m unittest discover -s tests`.

Dữ liệu gốc, bảng trung gian và mô hình không đưa vào Git. Các thông số đường dẫn và màu biểu đồ nằm trong [utils/chung.py](utils/chung.py).
