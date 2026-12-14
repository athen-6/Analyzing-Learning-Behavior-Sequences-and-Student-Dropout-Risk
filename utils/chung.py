import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLEAN = DATA / "clean"
ANALYSIS = DATA / "analysis"

COURSE = ["code_module", "code_presentation"]
KEY = COURSE + ["id_student"]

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

    # Hỗ trợ cả tên thư mục mới và tên cũ nhóm đang dùng.
    candidates = (
        DATA / "raw",
        ROOT / "data_raw",
        ROOT.parent / "data_raw",
        ROOT.parent / "open+university+learning+analytics+dataset",
    )
    for folder in candidates:
        if all((folder / name).is_file() for name in CSV_FILES):
            return folder
    # Giữ đường dẫn mặc định để check_setup có thể báo thiếu tệp rõ ràng.
    return candidates[0]


RAW = raw_folder()


RESULT_COLORS = {
    "Withdrawn": "#C34928",
    "Fail": "#AA6A00",
    "Pass": "#00796B",
    "Distinction": "#365DA8",
}


def set_style():
    import seaborn as sns

    sns.set_theme(
        style="whitegrid",
        font="DejaVu Sans",
        palette=["#365DA8", "#C34928", "#00796B", "#80559D", "#AA6A00"],
        rc={
            "figure.figsize": (9, 5),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "grid.alpha": 0.3,
            "savefig.dpi": 300,
        },
    )
