import sys
from pathlib import Path

import gradio as gr


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


BRANDS = [
    "volkswagen",
    "toyota",
    "ford",
    "renault",
    "fiat",
    "bmw",
    "mercedes-benz",
    "hyundai",
    "honda",
    "peugeot",
]

FUEL_TYPES = ["Benzin", "Dizel", "Hibrit", "LPG"]
TRANSMISSIONS = ["Manuel", "Otomatik"]
CITIES = [
    "İstanbul",
    "Ankara",
    "İzmir",
    "Bursa",
    "Antalya",
    "Adana",
    "Konya",
    "Gaziantep",
    "Kocaeli",
    "Mersin",
]


def normalize_brand(brand: str) -> str:
    return {
        "volkswagen": "Volkswagen",
        "toyota": "Toyota",
        "ford": "Ford",
        "renault": "Renault",
        "fiat": "Fiat",
        "bmw": "BMW",
        "mercedes-benz": "Mercedes-Benz",
        "hyundai": "Hyundai",
        "honda": "Honda",
        "peugeot": "Peugeot",
    }.get(brand, brand.title())


def build_features(
    marka: str,
    model: str,
    yakit: str,
    vites: str,
    yil: int,
    kilometre: float,
    fiyat: float,
    sehir: str,
) -> dict:
    return {
        "brand": normalize_brand(marka),
        "model": model.strip().title(),
        "fuel": yakit,
        "transmission": vites,
        "year": int(yil),
        "km": float(kilometre),
        "price": float(fiyat),
        "city": sehir,
    }


def verdict_text(anomaly_type: str, is_anomaly: bool) -> str:
    if anomaly_type == "Çok Ucuz":
        return "⚠️ Çok Ucuz — Dikkatli Olun!"
    if anomaly_type == "Çok Pahalı":
        return "🚨 Çok Pahalı"
    if is_anomaly:
        return "⚠️ Anomali — Detaylı İnceleyin"
    return "✅ Normal Fiyat"


def confidence_scores(is_anomaly: bool, anomaly_score_pct: float) -> dict[str, float]:
    anomaly_confidence = min(1.0, max(0.0, abs(anomaly_score_pct) / 100))
    if is_anomaly:
        anomaly_confidence = max(anomaly_confidence, 0.7)
    else:
        anomaly_confidence = min(anomaly_confidence, 0.3)

    normal_confidence = 1.0 - anomaly_confidence
    return {
        "Normal": round(normal_confidence, 2),
        "Anomali": round(anomaly_confidence, 2),
    }


def analyze_listing(
    marka: str,
    model: str,
    yakit: str,
    vites: str,
    yil: int,
    kilometre: float,
    fiyat: float,
    sehir: str,
):
    from src.anomaly import score_listing
    from src.explain import explain_listing

    features = build_features(marka, model, yakit, vites, yil, kilometre, fiyat, sehir)
    score = score_listing(features)
    explanation = explain_listing(features)

    verdict = verdict_text(score["anomaly_type"], score["is_anomaly"])
    detail = (
        f"Tahmin: {score['tahmin_fiyat']:,.0f} TL | "
        f"Fark: {score['anomaly_score_pct']:+.2f}%"
    )
    confidence = confidence_scores(score["is_anomaly"], score["anomaly_score_pct"])

    return verdict, detail, explanation["explanation"], confidence


with gr.Blocks(title="Araç Fiyat Anomali Dedektörü") as demo:
    gr.Markdown("# Araç Fiyat Anomali Dedektörü")

    with gr.Row():
        marka = gr.Dropdown(BRANDS, label="Marka", value="volkswagen")
        model = gr.Textbox(label="Model", value="Golf")
        yakit = gr.Dropdown(FUEL_TYPES, label="Yakıt", value="Benzin")
        vites = gr.Dropdown(TRANSMISSIONS, label="Vites", value="Otomatik")

    with gr.Row():
        yil = gr.Slider(1990, 2024, value=2018, step=1, label="Yıl")
        kilometre = gr.Number(label="Kilometre", value=85000)
        fiyat = gr.Number(label="Fiyat (TL)", value=450000)
        sehir = gr.Dropdown(CITIES, label="Şehir", value="İstanbul")

    analyze_button = gr.Button("Analiz Et", variant="primary")

    with gr.Row():
        verdict_output = gr.Textbox(label="Sonuç", lines=1)
        detail_output = gr.Textbox(label="Tahmin ve Fark", lines=1)

    explanation_output = gr.Textbox(label="SHAP Açıklaması", lines=2)
    confidence_output = gr.Label(label="Güven")

    inputs = [marka, model, yakit, vites, yil, kilometre, fiyat, sehir]
    outputs = [verdict_output, detail_output, explanation_output, confidence_output]

    analyze_button.click(
        fn=analyze_listing,
        inputs=inputs,
        outputs=outputs,
    )

    gr.Examples(
        examples=[
            ["volkswagen", "Golf", "Benzin", "Otomatik", 2018, 85000, 450000, "İstanbul"],
            ["renault", "Clio", "Dizel", "Manuel", 2016, 145000, 390000, "Ankara"],
            ["toyota", "Corolla", "Hibrit", "Otomatik", 2020, 65000, 900000, "İzmir"],
        ],
        inputs=inputs,
        outputs=outputs,
        fn=analyze_listing,
        cache_examples=False,
    )


if __name__ == "__main__":
    demo.launch(share=False, server_port=7860)
