from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


DATA_PATH = Path("data/processed/ilanlar_clean.csv")
MODEL_PATH = Path("models/price_model.pkl")
ENCODERS_PATH = Path("models/label_encoders.pkl")
SCALER_PATH = Path("models/scaler.pkl")

TURKISH_TO_ENGLISH = {
    "marka": "brand",
    "yil": "year",
    "fiyat": "price",
    "sehir": "city",
    "vites": "transmission",
    "yakit": "fuel",
    "ilan_tarihi": "date",
}

ENGLISH_TO_TURKISH = {value: key for key, value in TURKISH_TO_ENGLISH.items()}

FEATURE_COLUMNS_EN = ["brand", "model", "year", "arac_yasi", "km", "city", "transmission", "fuel"]
FEATURE_COLUMNS_TR = ["marka", "model", "yil", "arac_yasi", "km", "sehir", "vites", "yakit"]
TARGET_EN = "price"
TARGET_TR = "fiyat"


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={column: TURKISH_TO_ENGLISH.get(column, column) for column in df.columns})


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    if all(column in df.columns for column in FEATURE_COLUMNS_EN):
        return FEATURE_COLUMNS_EN
    if all(column in df.columns for column in FEATURE_COLUMNS_TR):
        return FEATURE_COLUMNS_TR
    missing = [column for column in FEATURE_COLUMNS_EN if column not in df.columns]
    raise ValueError(f"Eksik feature kolonları: {', '.join(missing)}")


def get_target_column(df: pd.DataFrame) -> str:
    if TARGET_EN in df.columns:
        return TARGET_EN
    if TARGET_TR in df.columns:
        return TARGET_TR
    raise ValueError("Target kolonu bulunamadı: price/fiyat")


def inverse_scaled_feature(values: np.ndarray, feature_name: str, scaler: Any) -> np.ndarray:
    feature_names = list(getattr(scaler, "feature_names_in_", []))
    if feature_name not in feature_names:
        return values

    feature_index = feature_names.index(feature_name)
    return (values - scaler.min_[feature_index]) / scaler.scale_[feature_index]


def evaluate_model(name: str, model: Any, X_test: pd.DataFrame, y_test: pd.Series, scaler: Any) -> dict[str, float]:
    predictions = model.predict(X_test)

    y_true_tl = inverse_scaled_feature(np.asarray(y_test), TARGET_EN, scaler)
    y_pred_tl = inverse_scaled_feature(np.asarray(predictions), TARGET_EN, scaler)

    mae = mean_absolute_error(y_true_tl, y_pred_tl)
    rmse = np.sqrt(mean_squared_error(y_true_tl, y_pred_tl))
    r2 = r2_score(y_true_tl, y_pred_tl)

    print(f"{name} sonuçları")
    print(f"MAE : {mae:,.2f} TL")
    print(f"RMSE: {rmse:,.2f} TL")
    print(f"R²  : {r2:.4f}")

    return {"mae": mae, "rmse": rmse, "r2": r2}


def train_models(df: pd.DataFrame) -> tuple[Any, dict[str, dict[str, float]]]:
    df = normalize_columns(df)
    feature_columns = get_feature_columns(df)
    target_column = get_target_column(df)

    X = df[feature_columns].copy()
    y = df[target_column].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    xgb_model = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        objective="reg:squarederror",
    )
    rf_model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
    )

    print("XGBoost modeli eğitiliyor...")
    xgb_model.fit(X_train, y_train)

    print("RandomForest baseline modeli eğitiliyor...")
    rf_model.fit(X_train, y_train)

    scaler = joblib.load(SCALER_PATH)
    metrics = {
        "xgboost": evaluate_model("XGBoost", xgb_model, X_test, y_test, scaler),
        "random_forest": evaluate_model("RandomForest", rf_model, X_test, y_test, scaler),
    }

    best_name = min(metrics, key=lambda model_name: metrics[model_name]["rmse"])
    best_model = xgb_model if best_name == "xgboost" else rf_model

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"En iyi model kaydedildi: {MODEL_PATH} ({best_name})")

    return best_model, metrics


def encode_value(value: Any, encoder: Any) -> int:
    text_value = "Bilinmiyor" if pd.isna(value) else str(value)
    classes = set(encoder.classes_)

    if text_value not in classes:
        text_value = "Bilinmiyor" if "Bilinmiyor" in classes else str(encoder.classes_[0])

    return int(encoder.transform([text_value])[0])


def scale_value(value: float, feature_name: str, scaler: Any) -> float:
    feature_names = list(getattr(scaler, "feature_names_in_", []))
    if feature_name not in feature_names:
        return float(value)

    feature_index = feature_names.index(feature_name)
    return float(value * scaler.scale_[feature_index] + scaler.min_[feature_index])


def get_raw_feature(features: dict[str, Any], english_name: str, default: Any = None) -> Any:
    turkish_name = ENGLISH_TO_TURKISH.get(english_name)
    if english_name in features:
        return features[english_name]
    if turkish_name and turkish_name in features:
        return features[turkish_name]
    return default


def predict_price(features_dict: dict[str, Any]) -> int:
    model = joblib.load(MODEL_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    scaler = joblib.load(SCALER_PATH)

    year = int(get_raw_feature(features_dict, "year"))
    km = float(get_raw_feature(features_dict, "km"))
    arac_yasi = float(get_raw_feature(features_dict, "arac_yasi", 2024 - year))

    encoded_features = {
        "brand": encode_value(get_raw_feature(features_dict, "brand"), encoders["brand"]),
        "model": encode_value(get_raw_feature(features_dict, "model"), encoders["model"]),
        "year": year,
        "arac_yasi": scale_value(arac_yasi, "arac_yasi", scaler),
        "km": scale_value(km, "km", scaler),
        "city": encode_value(get_raw_feature(features_dict, "city"), encoders["city"]),
        "transmission": encode_value(get_raw_feature(features_dict, "transmission"), encoders["transmission"]),
        "fuel": encode_value(get_raw_feature(features_dict, "fuel"), encoders["fuel"]),
    }

    X = pd.DataFrame([encoded_features], columns=FEATURE_COLUMNS_EN)
    scaled_prediction = np.asarray(model.predict(X))
    predicted_price = inverse_scaled_feature(scaled_prediction, TARGET_EN, scaler)[0]

    return int(round(predicted_price))


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"İşlenmiş veri bulunamadı: {path}")
    return pd.read_csv(path)


if __name__ == "__main__":
    cleaned_df = load_data()
    train_models(cleaned_df)
