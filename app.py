from pathlib import Path

import joblib
import numpy as np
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

# Ngưỡng mức nguy cơ, tính trên tỷ lệ bỏ học thực tế của các lượt học tương tự.
# Tỷ lệ chung của nhóm đủ điều kiện là khoảng 18,3%.
LOW_RISK = 0.15
HIGH_RISK = 0.25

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


@st.cache_resource(show_spinner=False)
def early_data():
    """Đọc lại đúng tập dữ liệu và cách chia train/test như lúc huấn luyện."""
    from notebooks.ngoc.du_bao import load_early, split
    x, y, keys = load_early()
    train, test, _ = split(x, y, keys)
    part = np.full(len(x), 'train', dtype=object)
    part[test] = 'test'
    data = x[FEATURES].copy()
    data['withdrawn'] = y.astype(int).values
    data['tap'] = part
    return data


@st.cache_resource(show_spinner=False)
def calibration():
    """Tính tỷ lệ bỏ học thực tế trên tập huấn luyện cho từng vùng điểm của mô hình.

    Cây dùng class_weight balanced nên điểm của cây bị đẩy lên quanh 50%,
    còn Naive Bayes cho điểm rất cực đoan. Vì vậy giao diện không đọc điểm thô
    như xác suất mà tra xem các lượt học rơi vào cùng vùng có bao nhiêu % bỏ học thật.
    """
    data = early_data()
    train = data[data['tap'] == 'train']
    x_train, y_train = train[FEATURES], train['withdrawn']
    info = {'base': float(y_train.mean()), 'upper': train[FEATURES].quantile(0.995)}

    tree = load_model(NGOC / MODELS['Decision Tree cải tiến'], stamp(NGOC / MODELS['Decision Tree cải tiến']))
    leaf = tree.apply(x_train[list(tree.feature_names_in_)])
    info['tree'] = y_train.groupby(leaf).agg(['mean', 'size'])

    nb = load_model(NGOC / MODELS['Gaussian Naive Bayes'], stamp(NGOC / MODELS['Gaussian Naive Bayes']))
    score = nb.predict_proba(x_train[list(nb.feature_names_in_)])[:, 1]
    edges = np.unique(np.quantile(score, np.linspace(0, 1, 11)))
    bins = np.clip(np.searchsorted(edges, score, side='right') - 1, 0, len(edges) - 2)
    info['nb_edges'] = edges
    info['nb'] = y_train.groupby(bins).agg(['mean', 'size'])
    return info


def similar_rate(name, model, frame):
    """Trả về tỷ lệ bỏ học thực tế và số lượt học tương tự trên tập huấn luyện."""
    cal = calibration()
    if name == 'Decision Tree cải tiến':
        leaf = int(model.apply(frame)[0])
        row = cal['tree'].loc[leaf]
    else:
        score = model.predict_proba(frame)[0, list(model.classes_).index(1)]
        edges = cal['nb_edges']
        b = int(np.clip(np.searchsorted(edges, score, side='right') - 1, 0, len(edges) - 2))
        row = cal['nb'].loc[b]
    return float(row['mean']), int(row['size'])


def risk_level(rate):
    if rate >= HIGH_RISK:
        return 'Cao', 'error'
    if rate >= LOW_RISK:
        return 'Trung bình', 'warning'
    return 'Thấp', 'success'


def pct(v):
    return f'{v * 100:.1f}%'.replace('.', ',')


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
    if v['clicks_4w'] > 0 and v['sites_4w'] == 0:
        errors.append('Có lượt nhấp thì phải truy cập ít nhất 1 tài nguyên.')
    if v['sites_4w'] > 0 and v['types_4w'] == 0:
        errors.append('Có tài nguyên đã truy cập thì phải có ít nhất 1 loại tài nguyên.')
    for i in range(1, 5):
        if v[f'days_w{i}'] > 0 and v[f'clicks_w{i}'] == 0:
            errors.append(f'Tuần {i} có ngày hoạt động thì phải có ít nhất 1 lượt nhấp.')
    return errors


def range_warnings(v):
    """Cảnh báo khi giá trị nhập vượt xa những gì có trong dữ liệu huấn luyện."""
    try:
        upper = calibration()['upper']
    except Exception:
        return []
    names = {'clicks_4w': 'tổng lượt nhấp', 'sites_4w': 'số tài nguyên', 'submissions_4w': 'số bài đã nộp'}
    return [f'Giá trị {label} ({int(v[c])}) lớn hơn hầu hết dữ liệu huấn luyện (99,5% lượt học dưới {int(upper[c])}), '
            'kết quả có thể kém tin cậy.' for c, label in names.items() if v[c] > upper[c]]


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
    score = float(model.predict_proba(frame)[0, list(model.classes_).index(1)])
    rate, size = similar_rate(name, model, frame)
    level, kind = risk_level(rate)

    with st.container(border=True):
        st.subheader(name)
        getattr(st, kind)(f'Mức nguy cơ: {level}')
        st.metric('Tỷ lệ bỏ học của các lượt học tương tự', pct(rate),
                  delta=f'{(rate - calibration()["base"]) * 100:+.1f} điểm so với tỷ lệ chung'.replace('.', ','),
                  delta_color='inverse')
        st.caption(f'Tính trên {size:,} lượt học có đặc điểm giống vậy trong tập huấn luyện.'.replace(',', '.'))
        with st.expander('Kết quả gốc của mô hình'):
            st.write('Nhãn dự đoán ở ngưỡng 0,5: ' + ('có nguy cơ bỏ học' if pred == 1 else 'chưa dự đoán bỏ học'))
            st.write('Điểm đầu ra lớp Withdrawn: ' + pct(score))
            st.caption('Điểm gốc không phải xác suất bỏ học. Cây dùng class_weight balanced nên điểm bị đẩy lên, '
                       'Naive Bayes thì cho điểm rất cực đoan.')
    return rate


def summary_card(rates: dict, actual=None):
    base = calibration()['base']
    st.info(f'Tỷ lệ bỏ học chung của các lượt học còn học tại ngày 28 là {pct(base)}. '
            'Mức thấp là dưới 15%, mức trung bình từ 15% đến dưới 25%, mức cao từ 25% trở lên.')
    if len(rates) == 2 and len({risk_level(r)[0] for r in rates.values()}) > 1:
        st.warning('Hai mô hình đang cho mức nguy cơ khác nhau, nên xem kết quả này một cách thận trọng.')
    if actual is not None:
        st.write('Kết quả thực tế của mẫu này: ' + ('**Withdrawn**' if actual == 1 else '**không bỏ học**'))
    st.caption('Dữ liệu 4 tuần đầu chỉ phân biệt được một phần. Trên tập kiểm tra, với Decision Tree cải tiến, '
               'nhóm mức cao có 23,8% bỏ học thật, nhóm mức thấp có 13,3%. Kết quả dùng để ưu tiên hỏi thăm, '
               'không dùng để kết luận một sinh viên chắc chắn sẽ bỏ học.')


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
            Bạn có thể nhập dữ liệu thủ công hoặc dùng một mẫu ẩn danh. Kết quả được quy đổi thành tỷ lệ bỏ học thực tế của các lượt học tương tự và chia thành ba mức nguy cơ.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

source = st.radio('Chọn nguồn đầu vào', ['Nhập tay', 'Mẫu có sẵn (ẩn danh)'], horizontal=True)
values = {}

actual = None

if source == 'Mẫu có sẵn (ẩn danh)':
    try:
        data = early_data()
        f1, f2 = st.columns(2)
        with f1:
            only_test = st.checkbox('Chỉ lấy mẫu trong tập kiểm tra', value=True,
                                    help='Tập kiểm tra là những lượt học mô hình chưa thấy khi huấn luyện.')
        with f2:
            outcome = st.selectbox('Kết quả thực tế của mẫu', ['Tất cả', 'Withdrawn', 'Không bỏ học'])
        pool = data[data['tap'] == 'test'] if only_test else data
        if outcome != 'Tất cả':
            pool = pool[pool['withdrawn'] == (1 if outcome == 'Withdrawn' else 0)]
        pool = pool.reset_index(drop=True)
        if 'sample_idx' not in st.session_state:
            st.session_state.sample_idx = 1
        st.session_state.sample_idx = min(st.session_state.sample_idx, len(pool))
        pick_col1, pick_col2 = st.columns([1, 1])
        with pick_col2:
            st.write('')
            if st.button('Lấy mẫu ngẫu nhiên', width='stretch'):
                st.session_state.sample_idx = int(np.random.randint(1, len(pool) + 1))
        with pick_col1:
            idx = st.number_input(f'Chọn số thứ tự mẫu (1 đến {len(pool):,})'.replace(',', '.'),
                                  min_value=1, max_value=len(pool), step=1, key='sample_idx')
        row = pool.iloc[int(idx) - 1]
        values = {c: int(row[c]) for c in FEATURES}
        actual = int(row['withdrawn'])
        st.caption('Mẫu đã ẩn danh, chỉ dùng để minh họa và đối chiếu với kết quả thực tế.')
        pretty = pd.DataFrame([
            {
                'Tổng lượt nhấp 4 tuần': values['clicks_4w'],
                'Tổng ngày hoạt động 4 tuần': values['days_4w'],
                'Số tài nguyên khác nhau': values['sites_4w'],
                'Số loại tài nguyên': values['types_4w'],
                'Số bài đã nộp': values['submissions_4w'],
                'Số ngày nộp bài': values['submission_days_4w'],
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
        for w in range_warnings(values):
            st.warning(w)
        st.markdown("<div class='section-title'>🌟 Kết quả dự đoán</div>", unsafe_allow_html=True)
        names = list(MODELS.keys()) if choice == 'So sánh cả hai' else [choice]
        cols = st.columns(len(names))
        rates = {}
        for name, col in zip(names, cols):
            with col:
                try:
                    rates[name] = prediction_card(name, values)
                except Exception as exc:
                    st.error(f'Không dự đoán được bằng {name}: {exc}')
        if rates:
            summary_card(rates, actual)

compact_metrics()

