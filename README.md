# Image-Based Classification of Five Rice Varieties Using CNN and MobileNetV2

Proyek Ujian Akhir Pembelajaran Mesin, Laboratorium Informatika, Universitas Muhammadiyah Malang.

**Nama:** (Olivia Saqina Wardany) | **NIM:** (202510370110057)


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
git clone <git clone https://github.com/olivsqn/rice-variety-classification.git>
cd <cd rice-variety-classification>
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

Alasan memilih kedua model: CNN buatan sendiri digunakan sebagai model pembanding karena memiliki struktur yang lebih sederhana dan dilatih dari awal. Jadi, kita bisa melihat kemampuan model sederhana dalam membedakan jenis beras. Sedangkan MobileNetV2 dipilih karena sudah dilatih menggunakan dataset ImageNet dan memiliki ukuran model yang ringan, sehingga lebih cocok digunakan pada aplikasi web yang memiliki keterbatasan sumber daya.

## 6. Hasil dan Analisis

| Model | Akurasi | Precision | Recall | F1-score | Waktu training (detik) | Parameter | Ukuran file (MB) |
|---|---|---|---|---|---|---|---|
| CNN | 0,9178 | 0,9279 | 0,9178 | 0,9160 | 554,8 | 111.301 | 1,41 |
| MobileNetV2 | 0,9840 | 0,9842 | 0,9840 | 0,9840 | 339,7 | 2.264.389 | 9,71 |
| MobileNetV2 (fine-tuned) | 0,9853 | 0,9854 | 0,9853 | 0,9853 | 523,3 | 2.264.389 | 21,94 |

Grafik pendukung ada di folder `results/`: kurva training (`kurva_training.png`), confusion
matrix (`cm_*.png`), contoh gambar, dan jumlah data per kelas.

**Analisis** 

Berdasarkan hasil pengujian terhadap 2.250 gambar, MobileNetV2 mendapatkan akurasi sebesar 98,40%, lebih tinggi dibandingkan CNN buatan sendiri yang hanya mendapatkan 91,78%. MobileNetV2 juga lebih unggul dalam precision, recall, dan F1-score. Hal ini menunjukkan bahwa fitur yang sudah dipelajari MobileNetV2 dari ImageNet membantunya mengenali perbedaan bentuk beras dengan lebih baik dibandingkan CNN yang dilatih dari awal.

Dari segi waktu pelatihan, MobileNetV2 lebih cepat, yaitu 339,7 detik, sedangkan CNN membutuhkan 554,8 detik. Hal ini karena pada MobileNetV2 hanya bagian lapisan akhirnya yang dilatih. Namun, CNN memiliki ukuran file yang jauh lebih kecil, yaitu 1,41 MB dengan 111.301 parameter, sedangkan MobileNetV2 berukuran 9,71 MB dengan 2.264.389 parameter.

Setelah dilakukan fine-tuning, akurasi MobileNetV2 meningkat dari 98,40% menjadi 98,53%. Namun, peningkatannya hanya sedikit, sekitar 0,13 poin, sedangkan waktu training bertambah sekitar 184 detik dan ukuran file menjadi 21,94 MB. Jadi, fine-tuning belum memberikan peningkatan yang terlalu signifikan pada dataset ini.

## 7. Keterbatasan

Dataset berisi gambar satu butir beras berlatar gelap dari satu setup kamera. Foto dengan latar,
pencahayaan, atau jumlah butir yang berbeda dapat menurunkan akurasi. Proyek ini juga hanya
memakai subset dari dataset asli.

## 8. Demo

Tautan aplikasi: (https://uap-rice-variety-classification.streamlit.app/)

## 9. Referensi

- Koklu, M., Cinar, I., & Taspinar, Y. S. (2021). Classification of rice varieties with deep
  learning methods. Computers and Electronics in Agriculture, 187, 106285.
  https://doi.org/10.1016/j.compag.2021.106285
- Rice Image Dataset, Kaggle:
  https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset
