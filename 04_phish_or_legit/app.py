
import json
from pathlib import Path

import streamlit as st
import tensorflow as tf

from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.pipeline import load_data, split, make_pipeline, predict
from src.deep_models import build_mlp_attention, build_rnn_attention

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = RESULTS_DIR / "models"

st.set_page_config(
    page_title="PHISH / OR LEGIT",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: #080F1D;
    color: #E8F0FA;
}
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}
h1, h2, h3, p, label {
    color: #E8F0FA !important;
}
.hero {
    padding: 28px;
    border: 1px solid #18344B;
    border-radius: 18px;
    background: linear-gradient(120deg, #102438, #10182B);
    margin-bottom: 25px;
}
.hero-title {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: 2px;
}
.hero-sub {
    color: #8DA9C2;
    font-size: 15px;
}
div.stButton > button {
    background: #00C2D1;
    color: #07121F;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    height: 48px;
    width: 100%;
}
div.stButton > button:hover {
    background: #36DCE5;
    color: #07121F;
}
textarea {
    background: #111E30 !important;
    color: white !important;
    border: 1px solid #24415A !important;
}
.metric-card {
    background: #111E30;
    border: 1px solid #203B53;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
}
.metric-value {
    font-size: 25px;
    font-weight: bold;
    color: #00D3DF;
}
.metric-label {
    color: #91A9BF;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    df = load_data()
    X_train, _, y_train, _ = split(df)

    nb = make_pipeline("nb").fit(X_train, y_train)
    lr = make_pipeline("lr").fit(X_train, y_train)

    mlp = tf.keras.models.load_model(
        MODELS_DIR / "mlp_attention.keras"
    )
    rnn = tf.keras.models.load_model(
        MODELS_DIR / "rnn_attention.keras"
    )

    with open(RESULTS_DIR / "tokenizer.json", encoding="utf-8") as file:
        tokenizer = tokenizer_from_json(file.read())

    with open(RESULTS_DIR / "metrics_all.json", encoding="utf-8") as file:
        metrics = json.load(file)

    return nb, lr, mlp, rnn, tokenizer, metrics


nb, lr, mlp, rnn, tokenizer, metrics = load_models()

st.markdown("""
<div class="hero">
    <div class="hero-title">🛡️ PHISH <span style="color:#00D3DF">/</span> OR LEGIT</div>
    <div class="hero-sub">AI-powered phishing message detection dashboard</div>
</div>
""", unsafe_allow_html=True)

st.subheader("Message analysis")
st.write("Paste a suspicious message to analyze it with four machine learning models.")

message = st.text_area(
    "Message to analyze",
    placeholder="Paste your email or SMS message here...",
    height=150
)

if st.button("ANALYZE MESSAGE"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        try:
            _, score_nb = predict(nb, message)
            _, score_lr = predict(lr, message)

            sequence = tokenizer.texts_to_sequences([message])
            padded = pad_sequences(
                sequence,
                maxlen=100,
                padding="post",
                truncating="post"
            )

            score_mlp = float(mlp.predict(padded, verbose=0)[0][0])
            score_rnn = float(rnn.predict(padded, verbose=0)[0][0])

            scores = {
                "Naive Bayes": score_nb,
                "Logistic Regression": score_lr,
                "MLP + Attention": score_mlp,
                "RNN + Attention": score_rnn
            }

            predictions = {
                name: "PHISHING" if score >= 0.5 else "LEGIT"
                for name, score in scores.items()
            }

            phishing_votes = sum(
                prediction == "PHISHING"
                for prediction in predictions.values()
            )

            st.divider()
            st.subheader("Analysis result")

            if phishing_votes >= 2:
                st.error("⚠️ Suspicious message — phishing detected by the majority of models.")
            else:
                st.success("Message classified as legitimate by the majority of models.")

            st.write(f"**Consensus: {phishing_votes}/4 models classify this message as phishing.**")

            col1, col2, col3, col4 = st.columns(4)

            for col, (name, score) in zip(
                [col1, col2, col3, col4],
                scores.items()
            ):
                with col:
                    st.markdown(
                        f"""
                        <div class="metric-card">
                            <div class="metric-label">{name}</div>
                            <div class="metric-value">{score:.1%}</div>
                            <div class="metric-label">Phishing score</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            st.subheader("Model decisions")

            for name, prediction in predictions.items():
                if prediction == "PHISHING":
                    st.error(f"{name}: {prediction}")
                else:
                    st.success(f"{name}: {prediction}")

        except Exception as error:
            st.error(f"Analysis error: {error}")

st.divider()

st.subheader("Model performance")
st.caption("Evaluation results on the test dataset.")

for name, values in metrics.items():
    st.markdown(f"**{name}**")
    cols = st.columns(4)

    for col, (metric, value) in zip(cols, values.items()):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{value:.1%}</div>
                    <div class="metric-label">{metric}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

st.divider()
st.caption(
    "Academic project — Phishing-style message detection. "
    "The dataset is synthetic. Predictions are experimental and should not "
    "be treated as proof that a real message is safe or malicious."
)
