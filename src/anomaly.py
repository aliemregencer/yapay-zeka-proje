from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


DATA_PATH = Path("data/processed/ilanlar_clean.csv")
SCORED_DATA_PATH = Path("data/processed/ilanlar_scored.csv")
PRICE_MODEL_PATH = Path("models/price_model.pkl")
ISOLATION_MODEL_PATH = Path("models/isolation_forest.pkl")
SCALER_PATH = Path("models/scaler.pkl")
ENCODERS_PATH = Path("models/label_encoders.pkl")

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

PRICE_FEATURE_COLUMNS = ["brand", "model", "year", "arac_yasi", "km", "city", "transmission", "fuel"]
ISOLATION_FEATURE_COLUMNS = ["km", "price", "arac_yasi", "transmission", "fuel"]
SCORED_COLUMNS = [
    "tahmin_fiyat",
    "anomaly_score_pct",
    "isolation_label",
    "is_anomaly",
    "anomaly_type",
]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={column: TURKISH_TO_ENGLISH.get(column, column) for column in df.columns})


def inverse_scaled_feature(values: np.ndarray, feature_name: str, scaler: Any) -> np.ndarray:
    feature_names = list(getattr(scaler, "feature_names_in_", []))
    if feature_name not in feature_names:
        return values.astype(float)

    feature_index = feature_names.index(feature_name)
    return (values.astype(float) - scaler.min_[feature_index]) / scaler.scale_[feature_index]


def scale_value(value: float, feature_name: str, scaler: Any) -> float:
    feature_names = list(getattr(scaler, "feature_names_in_", []))
    if feature_name not in feature_names:
        return float(value)

    feature_index = feature_names.index(feature_name)
    return float(value * scaler.scale_[feature_index] + scaler.min_[feature_index])


def encode_value(value: Any, encoder: Any) -> int:
    text_value = "Bilinmiyor" if pd.isna(value) else str(value)
    classes = set(encoder.classes_)

    if text_value not in classes:
        text_value = "Bilinmiyor" if "Bilinmiyor" in classes else str(encoder.classes_[0])

    return int(encoder.transform([text_value])[0])


def get_raw_feature(features: dict[str, Any], english_name: str, default: Any = None) -> Any:
    turkish_name = ENGLISH_TO_TURKISH.get(english_name)
    if english_name in features:
        return features[english_name]
    if turkish_name and turkish_name in features:
        return features[turkish_name]
    return default


def anomaly_type_from_scores(anomaly_score_pct: float, isolation_label: int) -> str:
    if anomaly_score_pct < -25:
        return "Çok Ucuz"
    if anomaly_score_pct > 25:
        return "Çok Pahalı"
    if isolation_label == -1:
        return "Çok Değişken"
    return "Normal"


def train_isolation_forest(df: pd.DataFrame) -> pd.DataFrame:
    scored_df = normalize_columns(df).copy()
    missing_columns = [column for column in ISOLATION_FEATURE_COLUMNS if column not in scored_df.columns]
    if missing_columns:
        raise ValueError(f"IsolationForest için eksik kolonlar: {', '.join(missing_columns)}")

    isolation_model = IsolationForest(
        contamination=0.05,
        random_state=42,
    )

    scored_df["isolation_label"] = isolation_model.fit_predict(scored_df[ISOLATION_FEATURE_COLUMNS])

    ISOLATION_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(isolation_model, ISOLATION_MODEL_PATH)
    print(f"IsolationForest modeli kaydedildi: {ISOLATION_MODEL_PATH}")

    return scored_df


def add_anomaly_scores(df: pd.DataFrame) -> pd.DataFrame:
    scored_df = normalize_columns(df).copy()
    missing_columns = [column for column in PRICE_FEATURE_COLUMNS + ["price"] if column not in scored_df.columns]
    if missing_columns:
        raise ValueError(f"Anomali skorları için eksik kolonlar: {', '.join(missing_columns)}")

    price_model = joblib.load(PRICE_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    if not ISOLATION_MODEL_PATH.exists():
        scored_df = train_isolation_forest(scored_df)
    isolation_model = joblib.load(ISOLATION_MODEL_PATH)

    predicted_scaled_price = np.asarray(price_model.predict(scored_df[PRICE_FEATURE_COLUMNS]))
    actual_scaled_price = scored_df["price"].to_numpy()

    predicted_price = inverse_scaled_feature(predicted_scaled_price, "price", scaler)
    actual_price = inverse_scaled_feature(actual_scaled_price, "price", scaler)

    scored_df["tahmin_fiyat"] = np.rint(predicted_price).astype(int)
    scored_df["anomaly_score_pct"] = np.where(
        predicted_price != 0,
        (actual_price - predicted_price) / predicted_price * 100,
        0,
    )
    scored_df["isolation_label"] = isolation_model.predict(scored_df[ISOLATION_FEATURE_COLUMNS])
    scored_df["is_anomaly"] = (
        scored_df["anomaly_score_pct"].abs() > 25
    ) | (scored_df["isolation_label"] == -1)
    scored_df["anomaly_type"] = [
        anomaly_type_from_scores(score, label)
        for score, label in zip(scored_df["anomaly_score_pct"], scored_df["isolation_label"])
    ]

    SCORED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(SCORED_DATA_PATH, index=False, encoding="utf-8-sig")
    print(f"Skorlu veri kaydedildi: {SCORED_DATA_PATH}")

    return scored_df


def score_listing(features_dict: dict[str, Any]) -> dict[str, Any]:
    price_model = joblib.load(PRICE_MODEL_PATH)
    isolation_model = joblib.load(ISOLATION_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoders = joblib.load(ENCODERS_PATH)

    year = int(get_raw_feature(features_dict, "year"))
    km = float(get_raw_feature(features_dict, "km"))
    price = float(get_raw_feature(features_dict, "price"))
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
        "price": scale_value(price, "price", scaler),
    }

    price_features = pd.DataFrame([{column: encoded_features[column] for column in PRICE_FEATURE_COLUMNS}])
    isolation_features = pd.DataFrame([{column: encoded_features[column] for column in ISOLATION_FEATURE_COLUMNS}])

    predicted_scaled_price = np.asarray(price_model.predict(price_features))
    predicted_price = inverse_scaled_feature(predicted_scaled_price, "price", scaler)[0]
    isolation_label = int(isolation_model.predict(isolation_features)[0])

    anomaly_score_pct = 0.0
    if predicted_price != 0:
        anomaly_score_pct = (price - predicted_price) / predicted_price * 100

    is_anomaly = abs(anomaly_score_pct) > 25 or isolation_label == -1
    anomaly_type = anomaly_type_from_scores(anomaly_score_pct, isolation_label)

    return {
        "tahmin_fiyat": int(round(predicted_price)),
        "anomaly_score_pct": float(anomaly_score_pct),
        "isolation_label": isolation_label,
        "is_anomaly": bool(is_anomaly),
        "anomaly_type": anomaly_type,
    }


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"İşlenmiş veri bulunamadı: {path}")
    return pd.read_csv(path)


if __name__ == "__main__":
    data = load_data()
    data = train_isolation_forest(data)
    scored_data = add_anomaly_scores(data)
    print(scored_data[SCORED_COLUMNS].head())
