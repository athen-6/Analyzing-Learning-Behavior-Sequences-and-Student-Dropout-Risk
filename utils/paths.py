import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLEAN = DATA / "clean"
ANALYSIS = DATA / "analysis"
REPORTS = ROOT / "reports"
FIGURES = ROOT / "figures"

CSV_FILES = (
    "assessments.csv",
    "courses.csv",
    "studentAssessment.csv",
    "studentInfo.csv",
    "studentRegistration.csv",
    "studentVle.csv",
    "vle.csv",
)


def raw_folder() -> Path:
    if os.getenv("OULAD_RAW_DIR"):
        return Path(os.environ["OULAD_RAW_DIR"]).expanduser().resolve()

    # Chỉ chọn một thư mục để tránh ghép nhầm hai bản dữ liệu.
    local = DATA / "raw"
    original = ROOT.parent / "open+university+learning+analytics+dataset"
    if original.is_dir() and not any(local.glob("*.csv")):
        return original
    return local


RAW = raw_folder()
