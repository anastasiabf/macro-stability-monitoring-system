# Macro Stability Monitoring System

**Sistem Pemantauan Stabilitas Makro Ekonomi Indonesia** — Dashboard interaktif untuk prediksi inflasi, analisis sentimen pasar, indeks ketidakpastian kebijakan, dan monitoring event perbankan.

## Fitur Utama

- **Prediksi Inflasi** — Random Forest (100 trees) + ARIMA gap-filling, MAE 0.225%, R² 0.892
- **Sentimen Pasar** — Dari media sosial (1.3M+ posts) dan berita online (~500K articles), dinormalisasi ke indeks 0-1
- **Indeks Harga Komoditas** — Pantauan 10 komoditas pangan strategis, diturunkan ke IHK dan korelasi sentimen
- **EPU & PPU Indices** — Economic & Political Policy Uncertainty Index dari analisis berita (Baker, Bloom & Davis 2016)
- **Bank Event Analysis** — Pipeline Kafka to Kafka menggunakan LLM Qwen untuk analisis ribuan berita perbankan dengan ekstraksi 5W1H, scoring, dan kategorisasi
- **API Server** — FastAPI endpoint `/api/predict` dengan opsi analisis LLM (OpenAI)

## Arsitektur

```
┌──────────────────┐   ┌──────────────────┐   ┌──────────────────┐
│   ETL Pipeline   │──▶│  Model Training  │──▶│    Dashboard     │
│  6 data sources  │   │  RF + ARIMA      │   │  Plotly.js HTML  │
│  + Elasticsearch │   │  + Feature Eng.  │   │  + FastAPI       │
└──────────────────┘   └──────────────────┘   └──────────────────┘
```

### Sumber Data

| Sumber | Deskripsi | Format |
|--------|-----------|--------|
| Media Sosial | Sentimen publik dari platform sosial | JSONL |
| Portal Berita | Sentimen dan analisis berita online | JSONL |
| Elasticsearch | EPU/PPU dari berita + bank events dari pipeline Kafka → Qwen LLM | ES Query |
| Bank Indonesia | BI Rate, M2 (likuiditas) | JSONL / Excel |
| BPS | Data inflasi aktual | Excel / CSV |
| Nilai Tukar | USD/IDR harian | Excel |

## Struktur Project

```
macro-stability-monitoring-system/
├── src/
│   ├── config.py              # Pydantic Settings (path, hyperparams)
│   ├── etl/
│   │   ├── extractors.py      # 6 data loaders (socmed, news, forex, dll)
│   │   ├── features.py        # Feature engineering + L2 normalization
│   │   ├── commodity.py       # Commodity → IHK → Sentimen derivation
│   │   ├── epu_ppu.py         # EPU & PPU indices dari Elasticsearch
│   │   └── bank_events.py     # Bank event analysis + LLM extraction
│   ├── pipeline/
│   │   ├── training_pipeline.py   # ETL → training → save model
│   │   └── prediction_pipeline.py # Load model → predict → forecast
│   ├── dashboard/
│   │   ├── charts.py          # Plotly chart builders
│   │   ├── layout.py          # HTML template + CSS Grid
│   │   ├── data_export.py     # JSON export untuk dashboard
│   │   └── generate.py        # Orchestrator → HTML
│   └── api/
│       ├── main.py            # FastAPI app
│       └── schemas.py         # Request/response models
├── scripts/
│   ├── train.py               # CLI: training pipeline
│   ├── generate_dashboard.py  # CLI: generate dashboard
│   └── serve.py               # CLI: start API server
├── data/
│   ├── count_data/            # Raw JSONL/Excel (gitignored)
│   ├── processed/             # Feature matrix Parquet (gitignored)
│   └── static/                # Reference data (tracked)
├── models/                    # Trained *.joblib (gitignored)
├── dashboard/                 # Output HTML (gitignored)
├── .env                       # Konfigurasi (gitignored)
├── pyproject.toml             # Dependencies
└── .gitignore
```

## Setup

### Prasyarat

- Python ≥ 3.11
- Elasticsearch (untuk EPU/PPU & bank events)
- (Opsional) OpenAI API key untuk LLM analysis

### Instalasi

```bash
# Clone repository
git clone <repo-url>
cd macro-stability-monitoring-system

# Buat virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .

# (Opsional) Install dev dependencies
pip install -e ".[dev]"
```

### Konfigurasi

Salin dan isi `.env`:

```env
# Elasticsearch
ES_HOST=your_host
ES_PORT=your_port
ES_USER=your_user
ES_PASS=your_pass

# API Server
API_SERVER_PORT=8921

# Dashboard Server
DASHBOARD_SERVER_PORT=8923

# OpenAI (opsional, untuk LLM analysis)
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

## Penggunaan

### 1. Training Model

```bash
python scripts/train.py
```

Menjalankan ETL → feature engineering → training Random Forest + ARIMA → evaluasi → save model.

### 2. Generate Dashboard

```bash
python scripts/generate_dashboard.py
```

Menghasilkan `dashboard/index.html` — static HTML dengan Plotly.js interaktif.

### 3. Serve API + Dashboard

```bash
python scripts/serve.py --port 8923
```

| Endpoint | Method | Fungsi |
|----------|--------|--------|
| `/` | GET | Dashboard HTML |
| `/api/predict` | POST | Prediksi inflasi + LLM analysis |
| `/api/health` | GET | Health check |
| `/docs` | GET | Swagger UI |

## API Prediction

```bash
curl -X POST http://localhost:8923/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "target_month": "2024-06",
    "bi_rate": 6.25,
    "analyze": true
  }'
```

Response mencakup prediksi inflasi, confidence interval, variabel yang digunakan, dan (opsional) analisis LLM.

## Metodologi

### Random Forest Inflation Model

- **18 fitur** input: likuiditas M2, BI Rate, USD/IDR, sentimen socmed & news, lag features
- **L2 Normalization** tiap fitur dibagi norm-nya untuk skala seragam, back-transform ke nilai riil
- **100 trees**, TimeSeriesSplit cross-validation
- **ARIMA(1,1,1)** untuk gap-filling variabel makro (M2, BI Rate, kurs)
- **MAE:** 0.225% | **RMSE:** 0.317% | **R²:** 0.892

### Commodity → IHK → Sentimen

- 10 komoditas pangan → weighted average → IHK
- Linear regression harga → slope & intercept → kalibrasi ke sentimen
- ARIMA forecast harga komoditas → prediksi IHK & sentimen ke depan

### Policy Uncertainty (EPU/PPU)

- Adaptasi metodologi Baker, Bloom & Davis (2016)
- Proporsi keyword articles / total articles per source
- Aggregasi daily → monthly, rata-rata seluruh sumber berita

### Bank Event Analysis

- **Pipeline:** Kafka → LLM (Qwen) → Kafka → Elasticsearch → Dashboard
- Berita perbankan diproses secara streaming melalui pipeline Kafka to Kafka
- LLM Qwen mengekstrak: bank_name, event_name, summary, 5W1H, impact, issue_score, scope, program
- Hasil analisis disimpan ke Elasticsearch untuk konsumsi dashboard
- Normalisasi 30+ varian nama bank, deduplikasi multi-bank events
- Visualisasi: pie chart per kategori, event cards dengan detail expandable

## Tech Stack

| Komponen | Teknologi |
|----------|-----------|
| Bahasa | Python 3.11+ |
| ML | scikit-learn (RandomForest), statsmodels (ARIMA) |
| Data | pandas, numpy |
| API | FastAPI, Uvicorn |
| Visualisasi | Plotly.js |
| LLM | OpenAI GPT-4o-mini |
| Dataset | Elasticsearch |
| Configuration | pydantic-settings, python-dotenv |