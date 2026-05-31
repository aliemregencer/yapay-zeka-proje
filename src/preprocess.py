from pathlib import Path
from typing import Iterable
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

RAW_DATA_PATH = Path("data/raw/ilanlar_raw.csv")
PROCESSED_DATA_PATH = Path("data/processed/ilanlar_clean.csv")
ENCODERS_PATH = Path("models/label_encoders.pkl")
SCALER_PATH = Path("models/scaler.pkl")

# Kolon isimlerini scraper çıktısıyla tam uyumlu hale getirdik
REQUIRED_COLUMNS = ["brand", "model", "year", "km", "price", "city", "transmission", "fuel", "date"]
CATEGORICAL_COLUMNS = ["brand", "model", "city", "transmission", "fuel"]
NUMERIC_COLUMNS = ["year", "km", "price"]
SCALE_COLUMNS = ["km", "arac_yasi", "price"]
FEATURE_COLUMNS = ["brand", "model", "year", "arac_yasi", "km", "city", "transmission", "fuel"]

def print_row_count(step_name: str, before_count: int, after_count: int) -> None:
    removed_count = before_count - after_count
    print(f"{step_name}: {before_count} -> {after_count} satır ({removed_count} satır silindi)")

def validate_columns(df: pd.DataFrame, required_columns: Iterable[str] = REQUIRED_COLUMNS) -> None:
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"Eksik kolonlar: {missing_text}")

def clean_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned_df = df.copy()
    for column in NUMERIC_COLUMNS:
        cleaned_df[column] = (
            cleaned_df[column]
            .astype(str)
            .str.replace(r"[^\d]", "", regex=True)
            .replace("", pd.NA)
        )
        cleaned_df[column] = pd.to_numeric(cleaned_df[column], errors="coerce")
    return cleaned_df

def drop_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    cleaned_df = df.copy()
    
    before_count = len(cleaned_df)
    cleaned_df = cleaned_df.dropna(subset=["price", "km"])
    cleaned_df = cleaned_df[(cleaned_df["price"] > 0) & (cleaned_df["km"] > 0)]
    print_row_count("Fiyat/km null veya sıfır temizliği", before_count, len(cleaned_df))

    before_count = len(cleaned_df)
    cleaned_df = cleaned_df[(cleaned_df["year"] >= 1990) & (cleaned_df["year"] <= 2026)]
    print_row_count("Yıl aralığı filtresi", before_count, len(cleaned_df))

    before_count = len(cleaned_df)
    cleaned_df = cleaned_df[cleaned_df["km"] <= 700000]
    print_row_count("Kilometre üst sınır filtresi", before_count, len(cleaned_df))

    before_count = len(cleaned_df)
    cleaned_df = cleaned_df[(cleaned_df["price"] >= 50000) & (cleaned_df["price"] <= 5000000)]
    print_row_count("Fiyat aralığı filtresi", before_count, len(cleaned_df))

    return cleaned_df

def add_vehicle_age(df: pd.DataFrame, reference_year: int = 2026) -> pd.DataFrame:
    cleaned_df = df.copy()
    cleaned_df["arac_yasi"] = reference_year - cleaned_df["year"]
    print(f"arac_yasi özelliği eklendi: arac_yasi = {reference_year} - year")
    return cleaned_df

def encode_categorical_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    encoded_df = df.copy()
    encoders: dict[str, LabelEncoder] = {}
    for column in CATEGORICAL_COLUMNS:
        encoder = LabelEncoder()
        encoded_df[column] = encoded_df[column].fillna("Bilinmiyor").astype(str)
        encoded_df[column] = encoder.fit_transform(encoded_df[column])
        encoders[column] = encoder
        print(f"{column} kolonu LabelEncoder ile dönüştürüldü ({len(encoder.classes_)} sınıf)")
    
    ENCODERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(encoders, ENCODERS_PATH)
    return encoded_df, encoders

def scale_numeric_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, MinMaxScaler]:
    scaled_df = df.copy()
    scaler = MinMaxScaler()
    scaled_df[SCALE_COLUMNS] = scaler.fit_transform(scaled_df[SCALE_COLUMNS])
    
    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    return scaled_df, scaler

def preprocess_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print(f"Başlangıç satır sayısı: {len(df)}")
    validate_columns(df)
    cleaned_df = clean_numeric_columns(df)
    cleaned_df = drop_invalid_rows(cleaned_df)
    cleaned_df = add_vehicle_age(cleaned_df)
    cleaned_df, _ = encode_categorical_columns(cleaned_df)
    cleaned_df, _ = scale_numeric_columns(cleaned_df)
    
    cleaned_df = cleaned_df.reset_index(drop=True)
    X = cleaned_df[FEATURE_COLUMNS].copy()
    
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(PROCESSED_DATA_PATH, index=False, encoding="utf-8-sig")
    print(f"Final satır sayısı: {len(cleaned_df)}")
    return cleaned_df, X

def load_and_preprocess(input_path: Path = RAW_DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(input_path)
    return preprocess_data(df)

if __name__ == "__main__":
    cleaned_data, feature_matrix = load_and_preprocess()
    print("\nÖn işleme tamamlandı. İlk 5 satır:")
    print(cleaned_data.head())