# Phân tích chuỗi hành vi học tập và nguy cơ bỏ học

Đồ án Khai thác dữ liệu sử dụng **Open University Learning Analytics Dataset (OULAD)**. Nhóm đã chạy bốn câu hỏi nghiên cứu trên dữ liệu OULAD. Xem [tổng hợp Bước 3](reports/TONG_HOP.md) để đối chiếu phạm vi, kết quả và hạn chế.

## Chạy thử trong VS Code

1. Mở thư mục `OULAD-Data-Mining` trong VS Code. Trên máy đã cấu hình ổ E, mở `OULAD.code-workspace` để dùng môi trường riêng của dự án.
2. Mở [notebook kiểm tra](notebooks/00_kiem_tra.ipynb), nhấn **Select Kernel** và chọn môi trường Python 3.13 đã cài các thư viện. Trên máy dùng ổ E, đường dẫn là `E:\OULAD-venv\Scripts\python.exe`.
3. Chọn **Run All**. Kiểm tra đường dẫn Python, vị trí bộ dữ liệu, đủ 7 tệp và phiên bản các thư viện. Lệnh này chỉ kiểm tra tên tệp, chưa đọc hay thay đổi nội dung CSV.

Có thể kiểm tra từ Terminal PowerShell tại thư mục gốc mà không cần kích hoạt môi trường.

```powershell
& 'E:\OULAD-venv\Scripts\python.exe' main.py
& 'E:\OULAD-venv\Scripts\python.exe' -m pip check
```

### Cài trên máy khác

Cài Python 3.13 cùng hai tiện ích **Python** và **Jupyter** của VS Code. Tạo môi trường mới tại thư mục gốc và chọn `.venv\Scripts\python.exe` làm kernel.

```powershell
py -3.13 -m venv .venv
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
& '.\.venv\Scripts\python.exe' main.py
```

## Bước 2 · Tiền xử lý

Mở [notebook tiền xử lý](notebooks/00_tien_xu_ly.ipynb) trong VS Code để xem nguồn, tình trạng khuyết, chuỗi theo ngày, giao dịch và đặc trưng dự báo. Xem [quy tắc xử lý và bảng đối chiếu](reports/preprocessing/README.md).

Trên máy đã có bảng Parquet, chọn **Run All** để xem kết quả. Sau khi lấy mã nguồn từ Git, cần tạo lại các bảng từ 7 CSV. Chạy lệnh sau trong thư mục gốc hoặc đặt `chay_lai = True` trong notebook.

```powershell
& 'E:\OULAD-venv\Scripts\python.exe' -m preprocessing.run
```

Nếu dùng môi trường khác, thay đường dẫn trên bằng Python của môi trường đó. Lệnh chia nhật ký thành từng phần trên ổ tạm, kiểm tra rồi ghi các tệp dẫn xuất vào `data/` và `reports/preprocessing/`. Lần chạy sau thay thế các tệp cùng tên. Giữ các bảng Parquet trên máy, chỉ commit mã nguồn và kết quả kiểm tra tổng hợp.

## Dữ liệu dùng chung

[Hàm chọn thư mục](utils/paths.py) dùng một nguồn duy nhất. Nếu đã đặt biến môi trường `OULAD_RAW_DIR`, chương trình sẽ dùng đường dẫn đó. Nếu không, chương trình tìm CSV trong `data/raw/`. Khi thư mục này chưa có CSV, chương trình tìm thư mục `open+university+learning+analytics+dataset` nằm cạnh dự án. Không cần chép thêm bộ dữ liệu.

Bộ gốc gồm `assessments.csv`, `courses.csv`, `studentAssessment.csv`, `studentInfo.csv`, `studentRegistration.csv`, `studentVle.csv` và `vle.csv`.

| Đường dẫn | Nội dung |
| --- | --- |
| `data/raw/` | Nơi đặt 7 tệp gốc khi không dùng thư mục tải về |
| `data/clean/` | Dữ liệu sau tiền xử lý chung |
| `data/analysis/{vy,thu,ngoc}/` | Đầu vào riêng cho từng phần phân tích |
| `preprocessing/` | Mã chuẩn bị dữ liệu ở Bước 2 |
| `utils/` | Đường dẫn, bảng màu và hàm lưu hình PNG ở 300 dpi |
| `reports/<tên phần>/` | Nhật ký xử lý và bảng kết quả tổng hợp |
| `figures/<tên phần>/` | Biểu đồ theo từng phần |

Giữ nguyên bản gốc. Ghi lý do và số bản ghi chịu ảnh hưởng khi xử lý giá trị khuyết, ngoại lệ hoặc khi xác định đối tượng nghiên cứu. Chỉ đưa các chỉ số do chương trình xuất ra vào báo cáo. Các thư mục dữ liệu được loại khỏi Git, trừ tệp `.gitkeep` giữ cấu trúc.

## Phân công và câu hỏi nghiên cứu

| Phụ trách | Notebook | Mục tiêu | Module |
| --- | --- | --- | --- |
| Vy | [RQ1](notebooks/vy/01_khai_pha_chuoi.ipynb) | Đối chiếu PrefixSpan và SPADE theo ngưỡng support, so sánh chuỗi giữa các nhóm kết quả | `sequence_mining/` |
| Thư | [EDA](notebooks/thu/02_eda.ipynb) | Khảo sát nhãn, hoạt động theo tuần và tài nguyên học tập | `eda/` |
| Thư | [RQ2](notebooks/thu/03_luat_ket_hop.ipynb) | So sánh Apriori và FP-Growth, phân tích luật có vế phải là Withdrawn | `association_rules/` |
| Ngọc | [RQ3](notebooks/ngoc/04_phan_lop.ipynb) | So sánh Decision Tree và Naive Bayes với dữ liệu bốn tuần đầu | `classification/` |
| Ngọc | [RQ4](notebooks/ngoc/05_phan_cum.ipynb) | Phân cụm K-Means, so sánh tỷ lệ bỏ học và tổng hợp báo cáo | `clustering/` |

## Bước 3 · Chạy và kiểm tra kết quả

Mở notebook tương ứng và chọn **Run All** để đọc các bảng và biểu đồ đã lưu. Đặt `chay_lai = True` để tính lại. Khi dùng mã nguồn trên máy khác, hãy chạy Bước 2 trước nếu muốn tính lại. Các notebook không nhúng danh sách cá nhân hay kết quả giả lập.

Chạy từng phần từ thư mục gốc bằng Python của dự án, sau khi chọn môi trường ở VS Code.

```powershell
python -m unittest sequence_mining.test_algorithms
python -m sequence_mining.run
python -m sequence_mining.plots
python -m eda.run
python -m association_rules.run
python -m association_rules.plots
python -m classification.run
python -m classification.plots
python -m clustering.run
python -m clustering.plots
```

Nếu Terminal chưa kích hoạt môi trường, thay `python` bằng `& 'E:\OULAD-venv\Scripts\python.exe'`. Chương trình dùng hạt giống 42 cho bước chia dữ liệu và các thuật toán có yếu tố ngẫu nhiên. Khi đo trên máy này, số luồng OpenBLAS, MKL và OpenMP được đặt bằng 1. Thời gian chạy thay đổi theo máy và tải hệ thống.

PrefixSpan và SPADE trong `sequence_mining/algorithms.py` xử lý các tập mục cùng ngày. Các phần phân tích khác dùng mlxtend và scikit-learn. Thư mục `reports/` chứa bảng số liệu và nhận xét theo từng câu hỏi. Các hình lưu ở `figures/` với độ phân giải 300 dpi. Mô hình, dự đoán và nhãn cụm riêng từng lượt chỉ lưu trên máy.

## Git tại máy

Kiểm tra trạng thái và lịch sử. Lệnh cuối cho biết quy tắc nào đang loại tệp CSV khỏi Git.

```powershell
git status --short --branch
git log --oneline
git check-ignore -v data/raw/studentVle.csv
```

<details>
<summary>Lệnh khởi tạo cho bản mã nguồn chưa có Git</summary>

Chỉ chạy một lần từ thư mục gốc nếu chưa có `.git/`. Tên trong ngoặc ở thông điệp commit đánh dấu phần việc. Git ghi tác giả theo tài khoản thực tế trên máy.

```powershell
git init -b main
git add -- .gitignore .gitattributes .vscode requirements.txt README.md main.py utils data preprocessing reports/preprocessing figures/preprocessing reports/TONG_HOP.md notebooks/00_kiem_tra.ipynb notebooks/00_tien_xu_ly.ipynb
git commit -m "chore: khoi tao du an OULAD va cau hinh VS Code"

git add -- notebooks/vy sequence_mining reports/sequence_mining figures/sequence_mining
git commit -m "chore(vy): them notebook khai pha chuoi RQ1"

git add -- notebooks/thu eda association_rules reports/eda reports/association_rules figures/eda figures/association_rules
git commit -m "chore(thu): them notebook EDA va luat ket hop RQ2"

git add -- notebooks/ngoc classification clustering reports/classification reports/clustering figures/classification figures/clustering
git commit -m "chore(ngoc): them notebook phan lop RQ3 va phan cum RQ4"
```

</details>
