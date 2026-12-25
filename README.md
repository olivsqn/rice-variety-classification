# Image-Based Classification of Five Rice Varieties Using CNN and MobileNetV2

Proyek Ujian Akhir Pembelajaran Mesin, Laboratorium Informatika, Universitas Muhammadiyah Malang.

**Nama:** (Olivia Saqina Wardany) | **NIM:** (202510370110057)

> Catatan untuk diri sendiri: ini template. Angka pada bagian Hasil harus diisi dari output
> training-mu sendiri, dan kalimat analisisnya ditulis ulang dengan bahasamu.

## 1. Deskripsi Proyek

Varietas beras berbeda dalam bentuk dan ukuran butir, dan pembedaan secara manual lambat serta
subjektif. Proyek ini membangun aplikasi web yang memprediksi varietas beras dari foto butir
beras. Tujuannya:

1. Membandingkan dua model deep learning (CNN buatan sendiri dan MobileNetV2) pada klasifikasi
   lima varietas beras.
2. Menyediakan aplikasi web sederhana untuk mencoba model.

## 2. Dataset

- **Nama:** Rice Image Dataset
- **Pembuat:** Murat Koklu
- **Sumber:** https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset
- **Isi:** 75.000 gambar butir beras, 5 kelas (Arborio, Basmati, Ipsala, Jasmine, Karacadag),
  masing-masing 15.000 gambar.
- **Yang dipakai:** subset 3.000 gambar per kelas (total 15.000) agar training lebih cepat.
  Pembagian 70:15:15 per kelas, yaitu 2.100 train, 450 validation, 450 test.

Referensi dataset:

Koklu, M., Cinar, I., & Taspinar, Y. S. (2021). Classification of rice varieties with deep
learning methods. Computers and Electronics in Agriculture, 187, 106285.
https://doi.org/10.1016/j.compag.2021.106285

## 3. Struktur Repository

```
.
├── app.py                      # aplikasi Streamlit
├── rice_classification.ipynb   # notebook training dan evaluasi (Google Colab)
├── requirements.txt
├── models/                     # cnn_rice.keras, mobilenet_rice.keras,
│                               # mobilenet_finetuned_rice.keras, class_names.json
├── results/                    # grafik dan comparison.csv dari notebook
├── samples/                    # (opsional) beberapa gambar contoh untuk demo
└── README.md
```

## 4. Instalasi dan Menjalankan Aplikasi

```bash
git clone <URL repository ini>
cd <nama folder>
pip install -r requirements.txt
streamlit run app.py
```

Dengan PDM:

```bash
pdm add streamlit tensorflow-cpu pillow numpy pandas
pdm run streamlit run app.py
```

Untuk mengulang training, buka `rice_classification.ipynb` di Google Colab, aktifkan GPU, lalu
jalankan semua sel (butuh `kaggle.json`).

## 5. Deskripsi Model

Kedua model memakai input 224x224, augmentasi yang sama (flip dan rotasi), optimizer Adam
(learning rate 1e-3), batch size 32, maksimal 15 epoch, dan EarlyStopping (patience 3).

| Model | Ringkasan |
|---|---|
| CNN buatan sendiri | 3 blok Conv2D + BatchNorm + MaxPooling (32, 64, 128 filter), GlobalAveragePooling, Dense 128, Dropout 0,3, Dense softmax 5 kelas |
| MobileNetV2 | Pretrained ImageNet, base dibekukan, GlobalAveragePooling, Dropout 0,3, Dense softmax 5 kelas |
| MobileNetV2 (fine-tuned) | 30 layer terakhir base dibuka, dilatih lagi maksimal 5 epoch dengan learning rate 1e-5 |

Alasan memilih kedua model: (tulis alasanmu sendiri, misalnya CNN sebagai pembanding dasar dan
MobileNetV2 sebagai model ringan berbasis transfer learning).

## 6. Hasil dan Analisis

Hasil pada data test (isi dari `results/comparison.csv`):

| Model | Akurasi | Precision | Recall | F1-score | Waktu training (detik) | Parameter | Ukuran file (MB) |
|---|---|---|---|---|---|---|---|
| CNN | ... | ... | ... | ... | ... | ... | ... |
| MobileNetV2 | ... | ... | ... | ... | ... | ... | ... |
| MobileNetV2 (fine-tuned) | ... | ... | ... | ... | ... | ... | ... |

Grafik pendukung ada di folder `results/`: kurva training (`kurva_training.png`), confusion
matrix (`cm_*.png`), contoh gambar, dan jumlah data per kelas.

**Analisis** (tulis dengan bahasamu sendiri setelah melihat hasil):

- Model mana yang lebih akurat dan berapa selisihnya?
- Model mana yang lebih ringan atau lebih cepat dilatih?
- Varietas mana yang paling sering tertukar dan kemungkinan alasannya?
- Apakah ada tanda overfitting pada kurva training?
- Apakah fine-tuning meningkatkan hasil?
- Hasil pada foto beras dari HP (di luar dataset), dan apa artinya bagi generalisasi model.

## 7. Keterbatasan

Dataset berisi gambar satu butir beras berlatar gelap dari satu setup kamera. Foto dengan latar,
pencahayaan, atau jumlah butir yang berbeda dapat menurunkan akurasi. Proyek ini juga hanya
memakai subset dari dataset asli.

## 8. Demo

Tautan aplikasi: (isi link Streamlit Community Cloud setelah deploy)

## 9. Referensi

- Koklu, M., Cinar, I., & Taspinar, Y. S. (2021). Classification of rice varieties with deep
  learning methods. Computers and Electronics in Agriculture, 187, 106285.
  https://doi.org/10.1016/j.compag.2021.106285
- Rice Image Dataset, Kaggle:
  https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset
