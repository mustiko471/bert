import streamlit as st
import pandas as pd
from transformers import pipeline

st.set_page_config(
    page_title="Analisis Sentimen BERT",
    layout="wide"
)

st.title("Analisis Sentimen Menggunakan BERT")

st.write("""
Aplikasi ini menggunakan BERT untuk menganalisis sentimen sebuah kalimat.
""")

@st.cache_resource
def load_model():

    classifier = pipeline(
        task="sentiment-analysis",
        model="nlptown/bert-base-multilingual-uncased-sentiment"
    )

    return classifier


classifier = load_model()

st.subheader("Input Kalimat")

teks = st.text_area(
    "Masukkan kalimat",
    height=150,
    value="Pelayanan aplikasi ini sangat baik dan mudah digunakan."
)

if st.button("Analisis"):

    if teks.strip() == "":

        st.warning("Masukkan kalimat terlebih dahulu.")

    else:

        hasil = classifier(teks)

        label = hasil[0]["label"]

        skor = hasil[0]["score"]

        st.subheader("Hasil Prediksi")

        st.success(f"Prediksi : {label}")

        st.metric(
            "Confidence Score",
            f"{skor:.2%}"
        )

# ==================
# CONTOH DATASET
# ==================

st.subheader("Contoh Kalimat")

data = pd.DataFrame({

    "Kalimat": [

        "Aplikasi ini sangat membantu.",

        "Saya puas dengan pelayanannya.",

        "Respon sistem sangat lambat.",

        "Tampilannya membingungkan.",

        "Fitur yang tersedia sangat lengkap."

    ]

})

st.dataframe(
    data,
    use_container_width=True
)

# ==================
# PENJELASAN
# ==================

with st.expander("ℹ️ Penjelasan Aplikasi"):

    st.write("""

Alur kerja aplikasi:

Input Teks

↓

Tokenizer BERT

↓

Embedding

↓

Encoder Transformer

↓

Analisis Konteks

↓

Prediksi Sentimen

""")