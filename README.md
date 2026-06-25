# Prediksi Harga Mobil Bekas Menggunakan Random Forest Berbasis Streamlit

## Deskripsi Proyek

Proyek ini merupakan implementasi model machine learning untuk memprediksi harga mobil bekas berdasarkan data kendaraan. Model yang digunakan adalah Random Forest Regressor dan aplikasi dibuat menggunakan Streamlit.

Aplikasi ini menerima input dari pengguna berupa nama mobil, tahun mobil, kilometer mobil, jenis bahan bakar, tipe penjual, transmisi, dan status pemilik sebelumnya. Setelah pengguna menekan tombol prediksi, aplikasi akan menampilkan estimasi harga mobil bekas dalam Rupiah.

## Latar Belakang

Harga mobil bekas dipengaruhi oleh banyak faktor, seperti merek atau nama mobil, tahun produksi, jarak tempuh, jenis bahan bakar, transmisi, tipe penjual, dan jumlah pemilik sebelumnya. Oleh karena itu, machine learning dapat digunakan untuk membantu memperkirakan harga mobil bekas berdasarkan pola data historis.

## Tujuan Proyek

Tujuan proyek ini adalah:

1. Membangun model machine learning untuk memprediksi harga mobil bekas.
2. Melakukan preprocessing data sebelum pelatihan model.
3. Melatih model menggunakan algoritma Random Forest Regressor.
4. Mengevaluasi model menggunakan metrik regresi.
5. Melakukan optimasi model menggunakan GridSearchCV.
6. Menyimpan model ke dalam file `.pkl`.
7. Mengimplementasikan model ke dalam aplikasi Streamlit agar dapat menerima input baru dari pengguna.

## Dataset

Dataset yang digunakan adalah dataset mobil bekas dari CarDekho. Dataset memiliki beberapa kolom utama, yaitu:

- name
- year
- selling_price
- km_driven
- fuel
- seller_type
- transmission
- owner

Pada proyek ini, harga asli pada dataset menggunakan Indian Rupee. Agar lebih relevan dengan pengguna di Indonesia, harga dikonversi ke Rupiah dengan asumsi:

```text
1 INR = Rp188
```

Target prediksi yang digunakan adalah:

```text
selling_price_idr
```

## Fitur yang Digunakan

Fitur input yang digunakan dalam model adalah:

- name
- year
- km_driven
- fuel
- seller_type
- transmission
- owner

Target prediksi:

- selling_price_idr

## Jenis Masalah Machine Learning

Proyek ini termasuk ke dalam jenis masalah regresi karena target yang diprediksi berupa angka, yaitu estimasi harga mobil bekas.

## Algoritma yang Digunakan

Algoritma yang digunakan adalah:

```text
Random Forest Regressor
```

Random Forest Regressor dipilih karena mampu menangani pola data yang kompleks dan cocok digunakan untuk kasus prediksi nilai numerik seperti harga mobil bekas.

## Preprocessing Data

Tahap preprocessing yang dilakukan adalah:

1. Membaca dataset.
2. Merapikan nama kolom.
3. Menghapus data kosong.
4. Mengonversi harga dari Indian Rupee ke Rupiah.
5. Memisahkan fitur dan target.
6. Mengubah data kategorikal menjadi numerik menggunakan One Hot Encoding.
7. Membagi data menjadi data latih dan data uji.

## Evaluasi Model

Model dievaluasi menggunakan metrik regresi berikut:

- MAE atau Mean Absolute Error
- RMSE atau Root Mean Squared Error
- R2 Score

Hasil evaluasi model:

```text
MAE      : Rp 31,724,137
RMSE     : Rp 74,018,362
R2 Score : 0.4920
```

## Optimasi Model

Optimasi model dilakukan menggunakan GridSearchCV untuk mencari kombinasi parameter terbaik pada Random Forest Regressor.

Parameter terbaik yang diperoleh:

```text
model__max_depth: 10
model__min_samples_split: 5
model__n_estimators: 200
```

## Struktur Folder

```text
prediksi-harga-mobil-bekas/
├── dataset/
│   └── car_data.csv
├── train_model.py
├── app.py
├── car_price_model.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Fungsi Setiap File

| File | Keterangan |
|---|---|
| dataset/car_data.csv | Dataset mobil bekas |
| train_model.py | Kode untuk preprocessing, training, evaluasi, optimasi, dan penyimpanan model |
| app.py | Kode aplikasi Streamlit |
| car_price_model.pkl | Model yang sudah dilatih dan disimpan |
| requirements.txt | Daftar library Python yang dibutuhkan |
| README.md | Dokumentasi proyek |
| .gitignore | File untuk mengecualikan folder atau file yang tidak perlu diunggah ke GitHub |

## Cara Menjalankan Proyek

### 1. Clone repository

```bash
git clone link-repository-anda
cd prediksi-harga-mobil-bekas
```

### 2. Buat virtual environment

```bash
python -m venv venv
```

Aktifkan virtual environment:

```bash
venv\Scripts\activate
```

### 3. Install library

```bash
pip install -r requirements.txt
```

### 4. Latih model

```bash
python train_model.py
```

### 5. Jalankan aplikasi

```bash
streamlit run app.py
```

Setelah dijalankan, aplikasi akan terbuka di browser melalui alamat:

```text
http://localhost:8501
```

## Cara Menggunakan Aplikasi

1. Pilih nama mobil.
2. Masukkan tahun mobil.
3. Masukkan kilometer mobil.
4. Pilih jenis bahan bakar.
5. Pilih tipe penjual.
6. Pilih jenis transmisi.
7. Pilih status pemilik sebelumnya.
8. Klik tombol Prediksi Harga.
9. Aplikasi akan menampilkan estimasi harga mobil bekas dalam Rupiah.

## Output Aplikasi

Output aplikasi berupa estimasi harga mobil bekas, misalnya:

```text
Estimasi harga mobil bekas: Rp 200.728.517
```

## Catatan

Hasil prediksi merupakan estimasi berdasarkan pola data pelatihan. Hasil ini bukan harga pasar final karena harga mobil bekas juga dapat dipengaruhi oleh kondisi fisik kendaraan, lokasi penjualan, pajak, kelengkapan surat, tren pasar, dan faktor lain yang tidak seluruhnya tersedia dalam dataset.