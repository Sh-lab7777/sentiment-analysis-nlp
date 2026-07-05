"""
Streamlit UI — Sentiment Analysis
Run: streamlit run app.py
"""

import os
import sys
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REVIEW_COLUMN_ALIASES = (
    'review',
    'review_text',
    'tweet_text',
    'full_text',
    'text',
    'content',
    'comment',
    'message',
)


def find_review_column(columns):
    normalized_columns = {
        str(column).strip().lower(): column
        for column in columns
    }
    for alias in REVIEW_COLUMN_ALIASES:
        if alias in normalized_columns:
            return normalized_columns[alias]
    return None


# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f0f1a; }
    .stApp { background-color: #0f0f1a; }
    
    .title-block {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #2a2a4a;
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .title-block h1 { color: #e0e0ff; font-size: 2.2rem; margin: 0; }
    .title-block p  { color: #8888aa; font-size: 1rem; margin: 0.4rem 0 0; }

    .result-pos {
        background: linear-gradient(135deg, #0d2b0d, #1a3d1a);
        border: 1px solid #2d6a2d;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    .result-neg {
        background: linear-gradient(135deg, #2b0d0d, #3d1a1a);
        border: 1px solid #6a2d2d;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    .result-label { font-size: 2rem; font-weight: 700; margin: 0; }
    .result-conf  { font-size: 1rem; opacity: 0.75; margin: 0.3rem 0 0; }

    .stat-box {
        background: #1a1a2e;
        border: 1px solid #2a2a4a;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .stat-num { font-size: 2rem; font-weight: 700; color: #a0a0ff; }
    .stat-lbl { font-size: 0.85rem; color: #8888aa; }

    .history-row {
        background: #1a1a2e;
        border: 1px solid #2a2a4a;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        margin-bottom: 0.4rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .badge-pos { background:#1a3d1a; color:#4caf50; padding:2px 10px; border-radius:20px; font-size:12px; }
    .badge-neg { background:#3d1a1a; color:#ef5350; padding:2px 10px; border-radius:20px; font-size:12px; }

    div[data-testid="stTextArea"] textarea {
        background-color: #1a1a2e !important;
        color: #e0e0ff !important;
        border: 1px solid #2a2a4a !important;
        border-radius: 10px !important;
        font-size: 15px !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #4a4aff, #7a4aff);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }
    .stSidebar { background-color: #12122a !important; }
</style>
""", unsafe_allow_html=True)


# ── Session State ─────────────────────────────────────────────
if 'history'    not in st.session_state: st.session_state.history    = []
if 'model_loaded' not in st.session_state: st.session_state.model_loaded = False
if 'predictor'  not in st.session_state: st.session_state.predictor  = None


# ── Load / Train Model ────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_or_train_model():
    model_dir = "models"
    classifier_path = os.path.join(model_dir, "classifier.pkl")

    if os.path.exists(classifier_path):
        from src.inference import SentimentPredictor
        return SentimentPredictor.load(model_dir), "loaded"
    else:
        # Train fresh
        from src.data_utils   import get_dataset, split_dataset
        from src.preprocessing import TextPreprocessor
        from src.features      import FeatureExtractor
        from src.models        import ModelTrainer
        from src.inference     import SentimentPredictor

        df = get_dataset(source='synthetic', n_samples=5000)
        X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df)

        preprocessor = TextPreprocessor()
        X_train_c = preprocessor.preprocess_series(X_train)
        X_test_c  = preprocessor.preprocess_series(X_test)

        extractor = FeatureExtractor(method='tfidf', max_features=30000, ngram_range=(1,2))
        X_train_f = extractor.fit_transform(X_train_c)
        X_test_f  = extractor.transform(X_test_c)

        trainer = ModelTrainer(results_dir='results')
        trainer.train_all(X_train_f, y_train, X_test_f, y_test)

        best_name, best_model = trainer.get_best_model()
        predictor = SentimentPredictor(preprocessor, extractor, best_model)
        predictor.save(model_dir)
        return predictor, "trained"


# ── Header ────────────────────────────────────────────────────
st.markdown("""
<div class="title-block">
  <h1>🎬 Sentiment Analyzer</h1>
  <p>NLP · TF-IDF · Machine Learning · IMDb / Amazon Reviews</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    show_explanation = st.toggle("Show word influence", value=True)
    show_history     = st.toggle("Show history",        value=True)
    st.markdown("---")

    st.markdown("### 📊 Session Stats")
    total = len(st.session_state.history)
    pos_n = sum(1 for h in st.session_state.history if h['label'] == 'positive')
    neg_n = total - pos_n

    c1, c2, c3 = st.columns(3)
    c1.metric("Total", total)
    c2.metric("😊 Pos", pos_n)
    c3.metric("😞 Neg", neg_n)

    if total > 0:
        fig_pie = go.Figure(go.Pie(
            labels=['Positive', 'Negative'],
            values=[pos_n, neg_n],
            hole=0.55,
            marker_colors=['#4caf50', '#ef5350'],
            textinfo='percent',
            showlegend=False
        ))
        fig_pie.update_layout(
            margin=dict(t=10, b=10, l=10, r=10),
            height=180,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#aaaacc'
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    st.markdown("---")
    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

    st.markdown("---")
    st.markdown("### 📁 Batch Predict")
    st.caption("CSV can use review, review_text, tweet_text, full_text, text, content, comment, or message")
    uploaded = st.file_uploader("Upload CSV", type=['csv'])

    if uploaded:
        df_up = pd.read_csv(uploaded)
        review_column = find_review_column(df_up.columns)
        if review_column is None:
            st.error("❌ No supported review text column found in CSV!")
        else:
            if review_column != 'review':
                df_up = df_up.rename(columns={review_column: 'review'})
            df_up['review'] = df_up['review'].astype(str).str.strip()
            df_up = df_up[df_up['review'] != '']
        if review_column is not None and df_up.empty:
            st.error("❌ The selected review column does not contain any text.")
        elif review_column is not None:
            st.caption(f"📄 {len(df_up)} rows found")
            st.dataframe(df_up[['review']].head(3), use_container_width=True)
            if st.button("🚀 Analyze All Rows", type="primary", use_container_width=True):
                with st.spinner(f"Analyzing {len(df_up)} reviews..."):
                    results = st.session_state.predictor.predict_batch(df_up['review'].tolist())
                df_up['predicted']  = [r['label'] for r in results]
                df_up['confidence'] = [f"{r.get('confidence', 0)*100:.1f}%" for r in results]
                st.session_state['batch_result'] = df_up
                st.success(f"✅ {len(df_up)} reviews classified!")

    if 'batch_result' in st.session_state:
        df_res = st.session_state['batch_result']
        pos_b = (df_res['predicted'] == 'positive').sum()
        neg_b = (df_res['predicted'] == 'negative').sum()
        st.markdown(f"😊 **{pos_b}** positive &nbsp;·&nbsp; 😞 **{neg_b}** negative")
        st.dataframe(df_res[['review','predicted','confidence']], use_container_width=True, height=180)
        st.download_button(
            "⬇️ Download Results CSV",
            df_res.to_csv(index=False),
            "predictions.csv", "text/csv",
            use_container_width=True
        )


# ── Load Model ────────────────────────────────────────────────
with st.spinner("🔄 Loading model... (first run may take ~30 seconds)"):
    predictor, status = load_or_train_model()
    st.session_state.predictor   = predictor
    st.session_state.model_loaded = True

if status == "trained":
    st.success("✅ Model trained & ready!")
else:
    st.success("✅ Model loaded!")


# ── Main Input ────────────────────────────────────────────────
st.markdown("#### 📝 Enter Review")

EXAMPLES = {
    "😊 Great movie": "This movie was absolutely fantastic! The acting was superb, the story was gripping and I couldn't take my eyes off the screen. A true masterpiece!",
    "😞 Bad product": "Terrible product. Stopped working after two days. Very poor quality and a complete waste of money. Would never buy again.",
    "😊 Amazing book": "One of the best books I have ever read. The characters were brilliant and the plot kept me hooked from start to finish.",
    "😞 Awful film":   "Boring, predictable and badly written. The worst film I have seen this year. Avoid at all costs.",
}

col_ex = st.columns(len(EXAMPLES))
selected_example = ""
for i, (label, text) in enumerate(EXAMPLES.items()):
    if col_ex[i].button(label, key=f"ex_{i}"):
        selected_example = text

review_text = st.text_area(
    label="Review",
    value=selected_example,
    placeholder="Type a movie or product review here...",
    height=130,
    label_visibility="collapsed"
)

col_btn1, col_btn2, _ = st.columns([2, 2, 6])
analyze_clicked = col_btn1.button("🔍 Analyze", type="primary")
col_btn2.button("🗑 Clear", on_click=lambda: None)


# ── Analysis ──────────────────────────────────────────────────
if analyze_clicked and review_text.strip():
    with st.spinner("Analyzing..."):
        if show_explanation:
            result = predictor.predict_with_explanation(review_text)
        else:
            result = predictor.predict(review_text)

    st.session_state.history.insert(0, {
        'text':  review_text[:80] + ('...' if len(review_text) > 80 else ''),
        'label': result['label'],
        'conf':  result.get('confidence', 0)
    })

    # ── Result Display ─────────────────────────────────────
    st.markdown("---")
    left, right = st.columns([1, 1])

    is_pos = result['label'] == 'positive'
    emoji  = "😊" if is_pos else "😞"
    css    = "result-pos" if is_pos else "result-neg"
    color  = "#4caf50" if is_pos else "#ef5350"
    conf   = result.get('confidence', 0)

    with left:
        st.markdown(f"""
        <div class="{css}">
          <div class="result-label" style="color:{color}">{emoji} {result['label'].upper()}</div>
          <div class="result-conf">Confidence: {conf*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        pos_p = result.get('positive_prob', conf if is_pos else 1-conf)
        neg_p = result.get('negative_prob', 1-conf if is_pos else conf)

        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=[pos_p * 100], y=['Sentiment'], orientation='h',
            name='Positive', marker_color='#4caf50',
            text=[f"Pos {pos_p*100:.1f}%"], textposition='inside'
        ))
        fig_bar.add_trace(go.Bar(
            x=[neg_p * 100], y=['Sentiment'], orientation='h',
            name='Negative', marker_color='#ef5350',
            text=[f"Neg {neg_p*100:.1f}%"], textposition='inside'
        ))
        fig_bar.update_layout(
            barmode='stack', height=90,
            margin=dict(t=5, b=5, l=5, r=5),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            showlegend=False, xaxis=dict(visible=False),
            yaxis=dict(visible=False), font_color='white'
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Word Influence ─────────────────────────────────────
    if show_explanation and 'top_features' in result and result['top_features']:
        st.markdown("##### 🔍 Word Influence")
        feats = result['top_features'][:12]
        words  = [f['word'] for f in feats]
        scores = [f['score'] for f in feats]
        colors = ['#4caf50' if s > 0 else '#ef5350' for s in scores]

        fig_feat = go.Figure(go.Bar(
            x=scores, y=words, orientation='h',
            marker_color=colors, text=[f"{s:.3f}" for s in scores],
            textposition='outside'
        ))
        fig_feat.update_layout(
            height=max(200, len(words) * 28),
            margin=dict(t=10, b=10, l=10, r=60),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(color='#8888aa', showgrid=True, gridcolor='#2a2a4a'),
            yaxis=dict(color='#ccccff'), font_color='#ccccff'
        )
        st.plotly_chart(fig_feat, use_container_width=True)


# ── History ───────────────────────────────────────────────────
if show_history and st.session_state.history:
    st.markdown("---")
    st.markdown("##### 🕒 Analysis History")
    for h in st.session_state.history[:8]:
        badge = f'<span class="badge-{"pos" if h["label"]=="positive" else "neg"}">{"😊 positive" if h["label"]=="positive" else "😞 negative"}</span>'
        conf_txt = f'{h["conf"]*100:.0f}%' if h["conf"] else ""
        st.markdown(f"""
        <div class="history-row">
          <span style="color:#ccccdd;font-size:13px;flex:1">{h['text']}</span>
          {badge}
          <span style="color:#8888aa;font-size:12px;margin-left:8px">{conf_txt}</span>
        </div>
        """, unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#555577;font-size:13px">'
    'Built with Python · Streamlit · scikit-learn · TF-IDF · NLTK'
    '</p>',
    unsafe_allow_html=True
)
