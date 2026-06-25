import streamlit as st
import pandas as pd
import joblib

# ===============================
# 1. Memuat model
# ===============================
model = joblib.load("car_price_model.pkl")

# ===============================
# 2. Membaca dataset untuk pilihan input
# ===============================
data = pd.read_csv("dataset/car_data.csv")

data.columns = (
    data.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# Mengambil daftar pilihan dari dataset
car_names = sorted(data["name"].dropna().unique())
fuel_options = sorted(data["fuel"].dropna().unique())
seller_options = sorted(data["seller_type"].dropna().unique())
transmission_options = sorted(data["transmission"].dropna().unique())
owner_options = sorted(data["owner"].dropna().unique())

min_year = int(data["year"].min())
max_year = int(data["year"].max())

# ===============================
# 3. Konfigurasi halaman
# ===============================
st.set_page_config(
    page_title="Prediksi Harga Mobil Bekas",
    page_icon="🚗",
    layout="centered"
)

st.title("Prediksi Harga Mobil Bekas")

st.write(
    "Aplikasi ini digunakan untuk memprediksi estimasi harga mobil bekas "
    "menggunakan algoritma Random Forest Regressor."
)

st.info(
    "Dataset asli menggunakan satuan Indian Rupee. "
    "Dalam proyek ini, harga dikonversi ke Rupiah dengan asumsi 1 INR = Rp188."
)

# ===============================
# 4. Form input pengguna
# ===============================
st.subheader("Masukkan Data Mobil")

name = st.selectbox(
    "Nama Mobil",
    car_names
)

year = st.number_input(
    "Tahun Mobil",
    min_value=min_year,
    max_value=2026,
    value=max_year
)

km_driven = st.number_input(
    "Kilometer Mobil",
    min_value=0,
    max_value=500000,
    value=50000
)

fuel = st.selectbox(
    "Jenis Bahan Bakar",
    fuel_options
)

seller_type = st.selectbox(
    "Tipe Penjual",
    seller_options
)

transmission = st.selectbox(
    "Transmisi",
    transmission_options
)

owner = st.selectbox(
    "Status Pemilik Sebelumnya",
    owner_options
)

# ===============================
# 5. Prediksi harga
# ===============================
if st.button("Prediksi Harga"):
    input_data = pd.DataFrame({
        "name": [name],
        "year": [year],
        "km_driven": [km_driven],
        "fuel": [fuel],
        "seller_type": [seller_type],
        "transmission": [transmission],
        "owner": [owner]
    })

    prediction = model.predict(input_data)[0]

    harga_rupiah = f"Rp {prediction:,.0f}".replace(",", ".")

    st.subheader("Hasil Prediksi")
    st.success(f"Estimasi harga mobil bekas: {harga_rupiah}")

    st.write("Data yang dimasukkan pengguna:")
    st.dataframe(input_data)

    st.caption(
        "Hasil prediksi merupakan estimasi berdasarkan pola data pelatihan, "
        "bukan harga pasar final."
    )