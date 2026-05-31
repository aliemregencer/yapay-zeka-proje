from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODEL_PATH = Path("models/price_model.pkl")
ENCODERS_PATH = Path("models/label_encoders.pkl")
SCALER_PATH = Path("models/scaler.pkl")
DEFAULT_SHAP_SUMMARY_PATH = Path("reports/figures/shap_summary.png")
DEFAULT_ANOMALY_SCATTER_PATH = Path("reports/figures/anomaly_scatter.png")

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

FEATURE_COLUMNS = ["brand", "model", "year", "arac_yasi", "km", "city", "transmission", "fuel"]
FEATURE_LABELS = {
    "brand": "marka",
    "model": "model",
    "year": "yıl",
    "arac_yasi": "araç yaşı",
    "km": "km",
    "city": "şehir",
    "transmission": "vites",
    "fuel": "yakıt",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={column: TURKISH_TO_ENGLISH.get(column, column) for column in df.columns})


def get_raw_feature(features: dict[str, Any], english_name: str, default: Any = None) -> Any:
    turkish_name = ENGLISH_TO_TURKISH.get(english_name)
    if english_name in features:
        return features[english_name]
    if turkish_name and turkish_name in features:
        return features[turkish_name]
    return default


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


def inverse_scaled_feature(values: np.ndarray, feature_name: str, scaler: Any) -> np.ndarray:
    feature_names = list(getattr(scaler, "feature_names_in_", []))
    values = values.astype(float)

    if feature_name not in feature_names:
        return values

    feature_index = feature_names.index(feature_name)
    return (values - scaler.min_[feature_index]) / scaler.scale_[feature_index]


def prepare_single_listing(features_dict: dict[str, Any]) -> pd.DataFrame:
    encoders = joblib.load(ENCODERS_PATH)
    scaler = joblib.load(SCALER_PATH)

    already_encoded = all(column in features_dict for column in FEATURE_COLUMNS)
    if already_encoded:
        return pd.DataFrame([{column: features_dict[column] for column in FEATURE_COLUMNS}])

    year = int(get_raw_feature(features_dict, "year"))
    km = float(get_raw_feature(features_dict, "km"))
    arac_yasi = float(get_raw_feature(features_dict, "arac_yasi", 2024 - year))

    row = {
        "brand": encode_value(get_raw_feature(features_dict, "brand"), encoders["brand"]),
        "model": encode_value(get_raw_feature(features_dict, "model"), encoders["model"]),
        "year": year,
        "arac_yasi": scale_value(arac_yasi, "arac_yasi", scaler),
        "km": scale_value(km, "km", scaler),
        "city": encode_value(get_raw_feature(features_dict, "city"), encoders["city"]),
        "transmission": encode_value(get_raw_feature(features_dict, "transmission"), encoders["transmission"]),
        "fuel": encode_value(get_raw_feature(features_dict, "fuel"), encoders["fuel"]),
    }

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def get_shap_values(model: Any, X: pd.DataFrame) -> np.ndarray:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    return np.asarray(shap_values)


def impact_level(value: float, max_abs_value: float) -> str:
    if max_abs_value == 0:
        return "düşük"

    ratio = abs(value) / max_abs_value
    if ratio >= 0.67:
        return "yüksek"
    if ratio >= 0.34:
        return "orta"
    return "düşük"


def explain_listing(features_dict: dict[str, Any]) -> dict[str, Any]:
    model = joblib.load(MODEL_PATH)
    X = prepare_single_listing(features_dict)
    shap_values = get_shap_values(model, X)[0]

    ranked_indices = np.argsort(np.abs(shap_values))[::-1][:3]
    max_abs_value = float(np.max(np.abs(shap_values))) if len(shap_values) else 0.0

    top_features = []
    explanation_parts = []

    for index in ranked_indices:
        feature_name = FEATURE_COLUMNS[index]
        shap_value = float(shap_values[index])
        level = impact_level(shap_value, max_abs_value)
        direction = "fiyatı artırıyor" if shap_value > 0 else "fiyatı düşürüyor"

        top_features.append(
            {
                "feature": FEATURE_LABELS.get(feature_name, feature_name),
                "shap_value": shap_value,
                "impact": level,
                "direction": direction,
            }
        )
        explanation_parts.append(f"{FEATURE_LABELS.get(feature_name, feature_name)} ({level})")

    explanation = (
        "Bu aracın fiyatını en çok etkileyen faktörler: "
        + ", ".join(explanation_parts)
    )

    return {
        "top_features": top_features,
        "explanation": explanation,
    }


def plot_shap_summary(
    df: pd.DataFrame,
    save_path: str | Path = DEFAULT_SHAP_SUMMARY_PATH,
) -> None:
    model = joblib.load(MODEL_PATH)
    plot_df = normalize_columns(df)
    X = plot_df[FEATURE_COLUMNS].copy()
    shap_values = get_shap_values(model, X)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure()
    shap.summary_plot(
        shap_values,
        X,
        feature_names=[FEATURE_LABELS[column] for column in FEATURE_COLUMNS],
        max_display=10,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_anomaly_scatter(
    df: pd.DataFrame,
    save_path: str | Path = DEFAULT_ANOMALY_SCATTER_PATH,
) -> None:
    plot_df = normalize_columns(df).copy()
    scaler = joblib.load(SCALER_PATH)

    if "tahmin_fiyat" not in plot_df.columns:
        raise ValueError("tahmin_fiyat kolonu bulunamadı. Önce anomaly skorlarını üretin.")

    if "gercek_fiyat" in plot_df.columns:
        actual_price = plot_df["gercek_fiyat"].to_numpy(dtype=float)
    elif "price" in plot_df.columns:
        actual_price = inverse_scaled_feature(plot_df["price"].to_numpy(), "price", scaler)
    else:
        raise ValueError("Gerçek fiyat kolonu bulunamadı: gercek_fiyat/price")

    predicted_price = plot_df["tahmin_fiyat"].to_numpy(dtype=float)
    is_anomaly = plot_df.get("is_anomaly", pd.Series(False, index=plot_df.index)).astype(bool)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 7))
    plt.scatter(
        predicted_price[~is_anomaly],
        actual_price[~is_anomaly],
        c="#2563eb",
        alpha=0.65,
        label="Normal",
        edgecolors="none",
    )
    plt.scatter(
        predicted_price[is_anomaly],
        actual_price[is_anomaly],
        c="#dc2626",
        alpha=0.8,
        label="Anomali",
        edgecolors="none",
    )

    min_value = float(min(predicted_price.min(), actual_price.min()))
    max_value = float(max(predicted_price.max(), actual_price.max()))
    plt.plot([min_value, max_value], [min_value, max_value], color="#111827", linestyle="--", linewidth=1)

    plt.xlabel("Tahmin Fiyatı (TL)")
    plt.ylabel("Gerçek Fiyat (TL)")
    plt.title("Tahmin Fiyatı ve Gerçek Fiyat Karşılaştırması")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    scored_path = Path("data/processed/ilanlar_scored.csv")
    clean_path = Path("data/processed/ilanlar_clean.csv")

    if scored_path.exists():
        scored_df = pd.read_csv(scored_path)
        plot_anomaly_scatter(scored_df)
    if clean_path.exists():
        clean_df = pd.read_csv(clean_path)
        plot_shap_summary(clean_df)
