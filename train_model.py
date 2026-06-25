import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ===============================
# 1. Membaca dataset
# ===============================
data = pd.read_csv("dataset/car_data.csv")

# Merapikan nama kolom agar aman digunakan
data.columns = (
    data.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

print("Jumlah data awal:", data.shape)
print("Kolom dataset:", data.columns.tolist())

print("\nJumlah data kosong:")
print(data.isnull().sum())

# ===============================
# 2. Membersihkan data
# ===============================
data = data.dropna()

# ===============================
# 3. Konversi harga ke Rupiah
# ===============================
# Dataset CarDekho menggunakan Indian Rupee.
# Pada proyek ini harga dikonversi ke Rupiah.
# Asumsi kurs: 1 INR = Rp188
INR_TO_IDR = 188
data["selling_price_idr"] = data["selling_price"] * INR_TO_IDR

# ===============================
# 4. Menentukan fitur dan target
# ===============================
features = [
    "name",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

target = "selling_price_idr"

X = data[features]
y = data[target]

# ===============================
# 5. Menentukan kolom kategorikal
# ===============================
categorical_features = [
    "name",
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

# ===============================
# 6. Preprocessing data
# ===============================
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

# ===============================
# 7. Membuat model Random Forest
# ===============================
model = RandomForestRegressor(random_state=42)

# Pipeline: preprocessing + model
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# ===============================
# 8. Membagi data latih dan data uji
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ===============================
# 9. Optimasi model dengan GridSearchCV
# ===============================
param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [10, 20, None],
    "model__min_samples_split": [2, 5]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

print("\nProses training dan optimasi model sedang berjalan...")
grid_search.fit(X_train, y_train)

# ===============================
# 10. Mengambil model terbaik
# ===============================
best_model = grid_search.best_estimator_

# ===============================
# 11. Prediksi data uji
# ===============================
y_pred = best_model.predict(X_test)

# ===============================
# 12. Evaluasi model
# ===============================
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nHasil Evaluasi Model")
print("====================")
print(f"MAE      : Rp {mae:,.0f}")
print(f"RMSE     : Rp {rmse:,.0f}")
print(f"R2 Score : {r2:.4f}")

print("\nParameter terbaik:")
print(grid_search.best_params_)

# ===============================
# 13. Menyimpan model
# ===============================
joblib.dump(best_model, "car_price_model.pkl")

print("\nModel berhasil disimpan sebagai car_price_model.pkl")