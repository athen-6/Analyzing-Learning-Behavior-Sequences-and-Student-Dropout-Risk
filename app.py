from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
NGOC = ROOT / 'data' / 'analysis' / 'ngoc'
REPORTS = ROOT / 'reports'
KEY = ['code_module', 'code_presentation', 'id_student']
FEATURES = [
    'clicks_4w', 'days_4w', 'sites_4w', 'types_4w',
    'clicks_w1', 'days_w1',
    'clicks_w2', 'days_w2',
    'clicks_w3', 'days_w3',
    'clicks_w4', 'days_w4',
    'submissions_4w', 'submission_days_4w'
]
MODELS = {
    'Decision Tree cải tiến': 'tree_balanced.joblib',
    'Gaussian Naive Bayes': 'nb.joblib',
}
FEATURE_HELP = {
    'clicks_w1': 'Tổng lượt nhấp trong tuần 1',
    'days_w1': 'Số ngày có hoạt động trong tuần 1',
    'clicks_w2': 'Tổng lượt nhấp trong tuần 2',
    'days_w2': 'Số ngày có hoạt động trong tuần 2',
    'clicks_w3': 'Tổng lượt nhấp trong tuần 3',
    'days_w3': 'Số ngày có hoạt động trong tuần 3',
    'clicks_w4': 'Tổng lượt nhấp trong tuần 4',
    'days_w4': 'Số ngày có hoạt động trong tuần 4',
    'sites_4w': 'Số tài nguyên khác nhau đã truy cập trong 4 tuần',
    'types_4w': 'Số loại tài nguyên khác nhau trong 4 tuần',
    'submissions_4w': 'Số bài đã nộp trong 4 tuần',
    'submission_days_4w': 'Số ngày có nộp bài trong 4 tuần',
}

st.set_page_config(page_title='OULAD | Dự đoán bỏ học', page_icon='🌷', layout='wide')

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #fffafc 0%, #f8fbff 55%, #f7fffb 100%);
    }
    .block-container {
        max-width: 1120px;
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #fff6fb 0%, #f5f8ff 100%);
        border-right: 1px solid rgba(173, 174, 210, 0.35);
    }
    .hero {
        background: linear-gradient(135deg, #ffd9eb 0%, #e5e4ff 55%, #dff7f0 100%);
        padding: 26px 28px;
        border-radius: 24px;
        border: 1px solid rgba(180, 170, 220, 0.35);
        box-shadow: 0 12px 30px rgba(184, 176, 222, 0.18);
        margin-bottom: 18px;
    }
    .hero h1 {
        color: #5c4b7d;
        margin: 0 0 8px 0;
        font-size: 2rem;
    }
    .hero p {
        color: #5c6476;
        margin: 0;
        line-height: 1.6;
    }
    .soft-card {
        background: rgba(255,255,255,0.9);
        border: 1px solid rgba(194, 195, 225, 0.45);
        border-radius: 18px;
        padding: 16px 18px;
        box-shadow: 0 8px 20px rgba(202, 206, 240, 0.12);
        height: 100%;
    }
    .soft-card h3 {
        margin: 0 0 6px 0;
        color: #65558f;
        font-size: 1.04rem;
    }
    .soft-card p, .soft-card li {
        color: #626b7a;
        margin: 0;
        line-height: 1.55;
        font-size: 0.96rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.85);
        border: 1px solid rgba(190, 196, 226, 0.38);
        border-radius: 18px;
        padding: 12px 10px;
        box-shadow: 0 8px 20px rgba(206, 208, 236, 0.12);
    }
    .section-title {
        color: #675b88;
        font-size: 1.2rem;
        font-weight: 700;
        margin: 16px 0 8px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def stamp(path: Path):
    return path.stat().st_mtime_ns


@st.cache_resource(show_spinner=False)
def load_model(path: Path, modified: int):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def read_csv(path: Path, modified: int):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def read_parquet(path: Path, modified: int, columns=None):
    return pd.read_parquet(path, columns=columns)


def model_ready(name: str):
    path = NGOC / MODELS[name]
    return path.is_file()


@st.cache_data(show_spinner=False)
def sample_features():
    feature_path = NGOC / 'features_4w.parquet'
    cohort_path = NGOC / 'cohort_4w.parquet'
    features = read_parquet(feature_path, stamp(feature_path))
    cohort = read_parquet(cohort_path, stamp(cohort_path), KEY + ['eligible'])
    merged = features.merge(cohort, on=KEY, validate='1:1')
    return merged.loc[merged['eligible'], FEATURES].reset_index(drop=True)


def comparison_table():
    path = REPORTS / 'decision_tree_comparison.csv'
    if not path.is_file():
        return None
    df = read_csv(path, stamp(path))
    if 'model' not in df.columns:
        return None
    df = df.copy()
    df['model'] = df['model'].replace({
        'Decision Tree ban dau': 'Decision Tree ban đầu',
        'Decision Tree cai tien': 'Decision Tree cải tiến',
        'Gaussian Naive Bayes': 'Gaussian Naive Bayes',
    })
    return df


def feature_dataframe(values: dict, fields: list[str]):
    return pd.DataFrame([[values.get(c, 0) for c in fields]], columns=fields)


def validate_values(v):
    errors = []
    if v['types_4w'] > v['sites_4w']:
        errors.append('Số loại tài nguyên không nên lớn hơn số tài nguyên khác nhau đã truy cập.')
    if v['submissions_4w'] == 0 and v['submission_days_4w'] > 0:
        errors.append('Nếu chưa nộp bài thì số ngày nộp bài nên bằng 0.')
    if v['submission_days_4w'] > v['submissions_4w']:
        errors.append('Số ngày nộp bài không nên lớn hơn số bài đã nộp.')
    for i in range(1, 5):
        if v[f'clicks_w{i}'] > 0 and v[f'days_w{i}'] == 0:
            errors.append(f'Tuần {i} có lượt nhấp thì nên có ít nhất 1 ngày hoạt động.')
    if v['days_4w'] == 0 and (v['sites_4w'] > 0 or v['types_4w'] > 0):
        errors.append('Nếu không có ngày hoạt động thì không nên có tài nguyên đã truy cập.')
    return errors


def input_block(default=None):
    default = default or {}
    values = {}
    st.markdown("<div class='section-title'>🌼 Nhập dữ liệu 4 tuần đầu</div>", unsafe_allow_html=True)
    st.caption('Chỉ nhập thông tin trong 4 tuần đầu của lượt học. Website sẽ tự tính tổng lượt nhấp và tổng ngày hoạt động.')

    week_cols = st.columns(4)
    for i, col in enumerate(week_cols, start=1):
        with col:
            st.markdown(f"<div class='soft-card'><h3>Tuần {i}</h3><p>Nhập hoạt động học tập của tuần này.</p></div>", unsafe_allow_html=True)
            values[f'clicks_w{i}'] = st.number_input(
                f'Lượt nhấp tuần {i}', min_value=0, step=1,
                value=int(default.get(f'clicks_w{i}', 0)), help=FEATURE_HELP[f'clicks_w{i}'], key=f'clicks_w{i}'
            )
            values[f'days_w{i}'] = st.number_input(
                f'Ngày hoạt động tuần {i}', min_value=0, max_value=7, step=1,
                value=int(default.get(f'days_w{i}', 0)), help=FEATURE_HELP[f'days_w{i}'], key=f'days_w{i}'
            )

    values['clicks_4w'] = sum(values[f'clicks_w{i}'] for i in range(1, 5))
    values['days_4w'] = sum(values[f'days_w{i}'] for i in range(1, 5))

    extra1, extra2 = st.columns(2)
    with extra1:
        values['sites_4w'] = st.number_input(
            'Số tài nguyên khác nhau đã truy cập', min_value=0, step=1,
            value=int(default.get('sites_4w', 0)), help=FEATURE_HELP['sites_4w']
        )
        values['types_4w'] = st.number_input(
            'Số loại tài nguyên khác nhau', min_value=0, step=1,
            value=int(default.get('types_4w', 0)), help=FEATURE_HELP['types_4w']
        )
    with extra2:
        values['submissions_4w'] = st.number_input(
            'Số bài đã nộp', min_value=0, step=1,
            value=int(default.get('submissions_4w', 0)), help=FEATURE_HELP['submissions_4w']
        )
        values['submission_days_4w'] = st.number_input(
            'Số ngày có nộp bài', min_value=0, max_value=28, step=1,
            value=int(default.get('submission_days_4w', 0)), help=FEATURE_HELP['submission_days_4w']
        )

    a, b = st.columns(2)
    a.metric('Tổng lượt nhấp 4 tuần', values['clicks_4w'])
    b.metric('Tổng ngày hoạt động 4 tuần', values['days_4w'])
    return values


def prediction_card(name: str, values: dict):
    path = NGOC / MODELS[name]
    model = load_model(path, stamp(path))
    fields = list(getattr(model, 'feature_names_in_', FEATURES))
    if set(fields) != set(FEATURES):
        raise ValueError('Tên đặc trưng của mô hình không khớp với giao diện hiện tại.')
    frame = feature_dataframe(values, fields)
    pred = int(model.predict(frame)[0])
    score = None
    if hasattr(model, 'predict_proba') and 1 in getattr(model, 'classes_', []):
        idx = list(model.classes_).index(1)
        score = float(model.predict_proba(frame)[0, idx])

    with st.container(border=True):
        st.subheader(name)
        if pred == 1:
            st.error('Kết quả: có nguy cơ bỏ học')
            short = 'Mô hình đang nghiêng về nhóm Withdrawn.'
        else:
            st.success('Kết quả: chưa dự đoán bỏ học')
            short = 'Mô hình đang nghiêng về nhóm không bỏ học.'
        st.caption(short)
        if score is not None:
            st.metric('Điểm đầu ra lớp Withdrawn', f'{score:.2%}')
            st.caption('Đây là điểm xác suất do mô hình trả về, dùng để tham khảo chứ không phải kết luận chắc chắn.')


def compact_metrics():
    df = comparison_table()
    if df is None:
        return
    keep = ['model', 'precision', 'recall', 'f1']
    view = df[keep].copy()
    for c in ['precision', 'recall', 'f1']:
        view[c] = (view[c] * 100).round(2)
    view = view.rename(columns={
        'model': 'Mô hình',
        'precision': 'Precision (%)',
        'recall': 'Recall (%)',
        'f1': 'F1-score (%)',
    })
    st.markdown("<div class='section-title'>🧪 Hiệu quả mô hình trên tập test</div>", unsafe_allow_html=True)
    st.dataframe(view, width='stretch', hide_index=True)


with st.sidebar:
    st.markdown('## 🌷 OULAD Demo')
    st.caption('Website minh họa dự đoán nguy cơ bỏ học')
    st.markdown('---')
    st.markdown('**Mô hình đang dùng**')
    st.caption('• Decision Tree cải tiến\n\n• Gaussian Naive Bayes')
    st.markdown('**Đầu vào cần có**')
    st.caption(
        '• Lượt nhấp và ngày hoạt động theo 4 tuần\n\n'
        '• Số tài nguyên và loại tài nguyên đã truy cập\n\n'
        '• Số bài đã nộp và số ngày nộp bài'
    )
    st.markdown('**Lưu ý**')
    st.caption('Kết quả chỉ phục vụ học thuật, không dùng thay thế đánh giá thực tế của giảng viên hoặc nhà trường.')

st.markdown(
    """
    <div class='hero'>
        <h1>🌸 Dự đoán nguy cơ bỏ học</h1>
        <p>
            Ứng dụng này chỉ tập trung vào chức năng dự đoán từ dữ liệu 4 tuần đầu của OULAD.
            Bạn có thể nhập dữ liệu thủ công hoặc dùng một mẫu ẩn danh để xem kết quả từ hai mô hình đã huấn luyện.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

source = st.radio('Chọn nguồn đầu vào', ['Nhập tay', 'Mẫu có sẵn (ẩn danh)'], horizontal=True)
values = {}

if source == 'Mẫu có sẵn (ẩn danh)':
    try:
        samples = sample_features()
        pick_col1, pick_col2 = st.columns([1, 2])
        with pick_col1:
            idx = st.number_input('Chọn số thứ tự mẫu', min_value=1, max_value=len(samples), value=1, step=1)
        values = samples.iloc[int(idx) - 1].to_dict()
        with pick_col2:
            st.caption('Mẫu này đã được ẩn danh và chỉ dùng để minh họa cách dự đoán.')
        pretty = pd.DataFrame([
            {
                'Tổng lượt nhấp 4 tuần': int(values['clicks_4w']),
                'Tổng ngày hoạt động 4 tuần': int(values['days_4w']),
                'Số tài nguyên khác nhau': int(values['sites_4w']),
                'Số loại tài nguyên': int(values['types_4w']),
                'Số bài đã nộp': int(values['submissions_4w']),
                'Số ngày nộp bài': int(values['submission_days_4w']),
            }
        ])
        st.dataframe(pretty, width='stretch', hide_index=True)
    except Exception as exc:
        st.warning(f'Chưa đọc được mẫu ẩn danh: {exc}')
        source = 'Nhập tay'

if source == 'Nhập tay':
    values = input_block({})

st.markdown("<div class='section-title'>🤖 Chọn mô hình</div>", unsafe_allow_html=True)
choice = st.selectbox('Mô hình dự đoán', ['So sánh cả hai', *MODELS.keys()])

can_predict = all(model_ready(name) for name in MODELS)
if not can_predict:
    missing = [name for name in MODELS if not model_ready(name)]
    st.error('Thiếu mô hình: ' + ', '.join(missing))

if st.button('Dự đoán ngay', type='primary', width='stretch', disabled=not can_predict):
    errors = validate_values(values)
    if errors:
        for e in errors:
            st.error(e)
    else:
        st.markdown("<div class='section-title'>🌟 Kết quả dự đoán</div>", unsafe_allow_html=True)
        names = list(MODELS.keys()) if choice == 'So sánh cả hai' else [choice]
        cols = st.columns(len(names))
        for name, col in zip(names, cols):
            with col:
                try:
                    prediction_card(name, values)
                except Exception as exc:
                    st.error(f'Không dự đoán được bằng {name}: {exc}')

compact_metrics()

