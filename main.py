import sys
from importlib.metadata import PackageNotFoundError, version

from utils.paths import CSV_FILES, RAW, ROOT


def check_setup() -> bool:
    print(f"Python {sys.version.split()[0]}  {sys.executable}")
    print(f"Thư mục dữ liệu  {RAW}")
    missing = [name for name in CSV_FILES if not (RAW / name).is_file()]
    print(f"Đã tìm thấy {len(CSV_FILES) - len(missing)}/{len(CSV_FILES)} tệp CSV.")
    if missing:
        print("Thiếu tệp", ", ".join(missing))

    ok = not missing
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for line in requirements.splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = "chưa cài"
        if installed != expected:
            ok = False
            print(f"{name:<16} {installed} (cần {expected})")
        else:
            print(f"{name:<16} {installed}")
    if not ok and not missing:
        print("Chạy python -m pip install -r requirements.txt trong môi trường dự án.")
    return ok


if __name__ == "__main__":
    sys.exit(0 if check_setup() else 1)
