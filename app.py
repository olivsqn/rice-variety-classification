import json
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

IMG_SIZE = (224, 224)
MODEL_DIR = "models"
RESULT_DIR = "results"
SAMPLE_DIR = "samples"

MODEL_FILES = {
    "CNN (buatan sendiri)": "cnn_rice.keras",
    "MobileNetV2": "mobilenet_rice.keras",
    "MobileNetV2 (fine-tuned)": "mobilenet_finetuned_rice.keras",
}
DEFAULT_CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
CONFIDENCE_WARN = 0.60

VARIETY_INFO = {
    "Arborio": "Butir pendek dan bulat, biasa dipakai untuk risotto.",
    "Basmati": "Butir panjang dan ramping, beraroma khas.",
    "Ipsala": "Varietas beras yang banyak ditanam di Turki.",
    "Jasmine": "Butir panjang, beraroma harum, teksturnya pulen.",
    "Karacadag": "Varietas beras yang banyak ditanam di Turki.",
}

st.set_page_config(page_title="Rice Variety Classifier", page_icon="🌾", layout="wide")


@st.cache_data
def load_class_names():
    path = os.path.join(MODEL_DIR, "class_names.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return DEFAULT_CLASSES


@st.cache_resource
def load_model(path):
    import tensorflow as tf

    return tf.keras.models.load_model(path, compile=False)


def available_models():
    return {
        name: os.path.join(MODEL_DIR, fname)
        for name, fname in MODEL_FILES.items()
        if os.path.exists(os.path.join(MODEL_DIR, fname))
    }


def predict(model, img):
    arr = np.asarray(img.convert("RGB").resize(IMG_SIZE), dtype="float32")
    return model.predict(np.expand_dims(arr, 0), verbose=0)[0]


classes = load_class_names()
models_found = available_models()

st.title("🌾 Rice Variety Classifier")
st.caption(
    "Klasifikasi lima varietas beras (Arborio, Basmati, Ipsala, Jasmine, Karacadag) "
    "dari foto butir beras menggunakan CNN dan MobileNetV2."
)

if not models_found:
    st.error(
        "File model tidak ditemukan di folder `models/`. "
        "Jalankan notebook training lalu letakkan file .keras di folder tersebut."
    )
    st.stop()

with st.sidebar:
    st.header("Pengaturan")
    choice = st.selectbox("Pilih model", list(models_found.keys()))
    compare_all = st.checkbox("Bandingkan semua model sekaligus", value=False)
    st.markdown("---")
    st.markdown(
        "**Tips foto:** gunakan satu butir beras dengan latar gelap dan polos, "
        "karena model dilatih dengan gambar seperti itu."
    )

tab_pred, tab_cmp, tab_about = st.tabs(["Prediksi", "Perbandingan Model", "Tentang"])

with tab_pred:
    img = None
    uploaded = st.file_uploader("Upload foto butir beras", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded)
    elif os.path.isdir(SAMPLE_DIR):
        samples = sorted(
            f for f in os.listdir(SAMPLE_DIR)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        if samples:
            pick = st.selectbox("Atau pilih gambar contoh", ["-"] + samples)
            if pick != "-":
                img = Image.open(os.path.join(SAMPLE_DIR, pick))

    if img is None:
        st.info("Upload gambar untuk mulai memprediksi.")
    else:
        col_img, col_res = st.columns(2)
        with col_img:
            st.image(img, caption="Gambar input", width="stretch")

        with col_res:
            targets = models_found if compare_all else {choice: models_found[choice]}
            for name, path in targets.items():
                probs = predict(load_model(path), img)
                top = int(probs.argmax())
                st.subheader(name)
                st.metric("Prediksi", classes[top], f"{probs[top] * 100:.1f}% yakin")
                if probs[top] < CONFIDENCE_WARN:
                    st.warning("Keyakinan rendah. Coba foto yang lebih jelas dengan latar gelap.")
                st.bar_chart(pd.Series(probs, index=classes, name="Probabilitas"))
            st.caption(VARIETY_INFO.get(classes[top], ""))

with tab_cmp:
    csv_path = os.path.join(RESULT_DIR, "comparison.csv")
    if os.path.exists(csv_path):
        st.subheader("Metrik pada data test")
        st.dataframe(pd.read_csv(csv_path), width="stretch")
    else:
        st.info("File results/comparison.csv belum ada.")

    for title, fname in [
        ("Kurva training", "kurva_training.png"),
        ("Contoh gambar dataset", "contoh_gambar.png"),
        ("Jumlah data per kelas", "jumlah_per_kelas.png"),
    ]:
        p = os.path.join(RESULT_DIR, fname)
        if os.path.exists(p):
            st.subheader(title)
            st.image(p, width="stretch")

    cm_files = sorted(
        f for f in os.listdir(RESULT_DIR) if f.startswith("cm_") and f.endswith(".png")
    ) if os.path.isdir(RESULT_DIR) else []
    if cm_files:
        st.subheader("Confusion matrix")
        cols = st.columns(len(cm_files))
        for col, f in zip(cols, cm_files):
            col.image(os.path.join(RESULT_DIR, f), caption=f[3:-4], width="stretch")

with tab_about:
    st.subheader("Dataset")
    st.markdown(
        "Rice Image Dataset oleh Murat Koklu (Kaggle), 75.000 gambar butir beras "
        "dengan 5 varietas (15.000 gambar per varietas). Proyek ini memakai subset "
        "3.000 gambar per varietas.\n\n"
        "Sumber: https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset"
    )
    st.subheader("Varietas")
    for c in classes:
        st.markdown(f"- **{c}**: {VARIETY_INFO.get(c, '-')}")
    st.subheader("Keterbatasan")
    st.markdown(
        "Model dilatih dengan gambar satu butir beras berlatar gelap dari satu setup "
        "kamera. Foto dengan latar atau pencahayaan lain, atau berisi banyak butir, "
        "bisa menghasilkan prediksi yang kurang akurat."
    )
