"""
HTML template — 2-page tabbed dashboard:
  Page 1: Makro & Inflasi (inflation prediction, EPU/PPU)
  Page 2: Perbankan & Regional (bank events, regional bank scoring)
"""

from __future__ import annotations

import json
from typing import Any


def _escape_json(obj: Any) -> str:
    """Serialize to valid JSON, converting pandas binary blobs to lists."""
    import numpy as np

    def _deep_convert(o: Any) -> Any:
        if isinstance(o, dict):
            if "bdata" in o and "dtype" in o:
                import pandas as pd
                try:
                    arr = pd.api.types.string_to_array(
                        o["bdata"], o["dtype"]
                    ) if hasattr(pd.api.types, 'string_to_array') else None
                    if arr is None:
                        import base64
                        raw = base64.b64decode(o["bdata"])
                        arr = np.frombuffer(raw, dtype=np.dtype(o["dtype"]))
                    return arr.tolist()
                except Exception:
                    return []
            return {k: _deep_convert(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_deep_convert(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if hasattr(o, 'isoformat'):
            return o.isoformat()
        return o

    cleaned = _deep_convert(obj)
    return json.dumps(cleaned, ensure_ascii=False)


def build_html(
    charts: dict[str, dict],
    dashboard_data: dict,
    *,
    metrics: dict | None = None,
    latest: dict | None = None,
    api_base_url: str = "http://localhost:8921",
    title: str = "Macro Stability Monitoring — Dashboard Prediksi Inflasi Interaktif",
) -> str:
    meta = dashboard_data.get("metadata", {})
    metrics = metrics or dashboard_data.get("model_metrics", {})
    latest = latest or dashboard_data.get("latest_prediction", {})

    _empty_dict: dict = {}
    _bank_score_json = _escape_json(dashboard_data.get("bank_score_initial", _empty_dict))

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  *,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
  body {{
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
    background: #f0f2f5; color: #2d3436; line-height: 1.5;
  }}

  /* Header */
  .header {{
    background: linear-gradient(135deg, #0d1b4a 0%, #1a3a7a 50%, #1a5276 100%);
    color: white; padding: 20px 36px;
    display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: 16px;
  }}
  .header h1 {{ font-size: 1.35rem; font-weight: 700; }}
  .header .subtitle {{ font-size: 0.82rem; opacity: 0.8; margin-top: 4px; }}
  .header .meta {{ font-size: 0.78rem; opacity: 0.78; text-align: right; line-height: 1.7; }}

  /* Tab navigation */
  .tab-bar {{
    max-width: 1440px; margin: 0 auto; padding: 12px 20px 0;
    display: flex; gap: 4px;
  }}
  .tab-btn {{
    padding: 10px 24px; border: none; border-radius: 10px 10px 0 0;
    font-size: 0.85rem; font-weight: 600; cursor: pointer;
    font-family: inherit; color: #5a6c7d;
    background: #e0e3e8; transition: all 0.2s;
  }}
  .tab-btn:hover {{ background: #d0d4da; }}
  .tab-btn.active {{
    background: white; color: #1a237e;
    box-shadow: 0 -2px 6px rgba(0,0,0,0.04);
  }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}

  /* Control panel */
  .controls {{
    max-width: 1440px; margin: 0 auto; padding: 18px 20px 0;
  }}
  .control-card {{
    background: white; border-radius: 14px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    padding: 16px 20px; margin-bottom: 16px;
  }}
  .control-card h3 {{ font-size: 0.85rem; color: #1a237e; margin-bottom: 12px; }}
  .control-row {{
    display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-end;
  }}
  .control-group {{
    display: flex; flex-direction: column; gap: 4px; min-width: 130px;
  }}
  .control-group label {{
    font-size: 0.7rem; font-weight: 600; color: #5a6c7d;
    text-transform: uppercase; letter-spacing: 0.4px;
  }}
  .control-group input, .control-group select {{
    padding: 8px 12px; border: 1.5px solid #dde; border-radius: 8px;
    font-size: 0.9rem; font-family: inherit;
    transition: border-color 0.2s; background: #fafbfc;
  }}
  .control-group input:focus, .control-group select:focus {{
    outline: none; border-color: #1a3a7a; background: white;
  }}
  .control-group input::placeholder {{ color: #bbb; font-size: 0.78rem; }}
  .control-group .hint {{ font-size: 0.65rem; color: #aab; }}

  button {{
    padding: 10px 24px; border: none; border-radius: 8px;
    font-size: 0.88rem; font-weight: 600; cursor: pointer;
    transition: all 0.2s; font-family: inherit;
    display: flex; align-items: center; gap: 6px;
    align-self: flex-end;
  }}
  .btn-predict {{
    background: linear-gradient(135deg, #1a3a7a, #1a5276);
    color: white; min-width: 140px; justify-content: center;
  }}
  .btn-predict:hover {{ transform: translateY(-1px); box-shadow: 0 4px 12px rgba(26,58,122,0.3); }}
  .btn-predict:disabled {{ opacity: 0.6; cursor: not-allowed; transform: none; }}
  .btn-reset {{ background: #f0f2f5; color: #555; }}
  .btn-reset:hover {{ background: #e0e3e8; }}

  .checkbox-group {{
    display: flex; align-items: center; gap: 6px; font-size: 0.82rem;
  }}
  .checkbox-group input[type=checkbox] {{ width: 16px; height: 16px; }}


  /* Dashboard grid */
  .dashboard {{
    max-width: 1440px; margin: 0 auto; padding: 10px 20px 32px;
    display: grid;
    grid-template-columns: 2fr 1fr;
    grid-template-rows: auto auto auto auto auto auto auto;
    gap: 18px;
  }}

  .card {{
    background: white; border-radius: 14px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    padding: 18px 20px; overflow: hidden;
  }}
  .card-title {{
    font-size: 0.76rem; font-weight: 650; text-transform: uppercase;
    letter-spacing: 0.4px; color: #5a6c7d;
    margin-bottom: 8px; padding-bottom: 8px;
    border-bottom: 1px solid #eef0f3;
  }}

  .card-inflasi {{ grid-column: 1 / -1; grid-row: 1; }}
  .card-sentiment {{ grid-column: 1; grid-row: 2; }}
  .card-birate   {{ grid-column: 2; grid-row: 2; }}
  .card-forex    {{ grid-column: 1; grid-row: 3; }}
  .card-liquidity {{ grid-column: 2; grid-row: 3; }}
  .card-ihk      {{ grid-column: 1; grid-row: 4; }}
  .card-features {{ grid-column: 2; grid-row: 4; }}
  .card-metrics  {{ grid-column: 1; grid-row: 5; }}
  .card-commodities {{ grid-column: 1 / -1; grid-row: 6; }}
  .card-correlation {{ grid-column: 1 / -1; grid-row: 7; }}
  .card-comparison {{ grid-column: 1 / -1; grid-row: 8; }}

  .metrics-grid {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 12px;
  }}
  .metric-box {{
    text-align: center; padding: 14px 8px; border-radius: 10px;
    background: #f7f8fa; border: 1px solid #eef0f3;
  }}
  .metric-box .metric-value {{ font-size: 1.3rem; font-weight: 700; color: #0d1b4a; }}
  .metric-box .metric-label {{ font-size: 0.68rem; color: #7f8c9b; text-transform: uppercase; }}

  /* Analysis panel */
  .analysis-section {{
    max-width: 1440px; margin: 0 auto; padding: 0 20px 32px;
  }}
  .analysis-card {{
    background: white; border-radius: 14px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    padding: 24px 28px;
  }}
  .analysis-card h3 {{ color: #1a237e; margin-bottom: 16px; font-size: 1rem; }}
  .analysis-section-block {{
    margin-bottom: 18px; padding: 14px 16px;
    background: #f8f9fb; border-radius: 10px; border-left: 3px solid #1a3a7a;
  }}
  .analysis-section-block h4 {{
    font-size: 0.8rem; color: #1a237e; text-transform: uppercase;
    letter-spacing: 0.4px; margin-bottom: 6px;
  }}
  .analysis-section-block p {{ font-size: 0.88rem; color: #444; line-height: 1.7; white-space: pre-wrap; }}
  .collapsed {{ display: none; }}

  /* ===== Methodology box ===== */
  .methodology {{
    max-width: 1440px; margin: 0 auto; padding: 0 20px 16px;
  }}
  .methodology-card {{
    background: #f8f9fb; border-radius: 12px; padding: 20px 24px;
    border-left: 4px solid #1a3a7a; font-size: 0.82rem; line-height: 1.7;
  }}
  .methodology-card h3 {{ color: #1a237e; margin-bottom: 8px; }}
  .methodology-card p {{ color: #555; margin-bottom: 6px; }}

  /* Loading spinner */
  .spinner {{
    display: inline-block; width: 16px; height: 16px;
    border: 2px solid rgba(255,255,255,0.3);
    border-top-color: white; border-radius: 50%;
    animation: spin 0.6s linear infinite;
  }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}

  .status-msg {{ font-size: 0.8rem; padding: 6px 12px; border-radius: 6px; margin-top: 8px; }}
  .status-msg.success {{ background: #d4edda; color: #155724; }}
  .status-msg.error {{ background: #f8d7da; color: #721c24; }}
  .status-msg.loading {{ background: #fff3cd; color: #856404; }}

  /* Responsive */
  @media (max-width: 960px) {{
    .dashboard {{ grid-template-columns: 1fr; }}
    .card-inflasi, .card-sentiment, .card-birate,
    .card-forex, .card-liquidity, .card-ihk, .card-features, .card-metrics, .card-commodities {{
      grid-column: 1;
    }}
    .header {{ flex-direction: column; text-align: center; }}
    .header .meta {{ text-align: center; }}
    .control-row {{ flex-direction: column; }}
    .tab-bar {{ overflow-x: auto; }}
  }}

  .js-plotly-plot .plotly .modebar {{ opacity: 0.25; transition: opacity 0.2s; }}
  .js-plotly-plot .plotly .modebar:hover {{ opacity: 1; }}

  .footer {{ text-align: center; font-size: 0.72rem; color: #a0aab4; padding: 12px; }}
</style>
</head>
<body>

<div class="header">
  <div>
    <h1>📊 Sistem Pemantauan Stabilitas Makro Ekonomi Indonesia</h1>
    <div class="subtitle">Inflasi • Sektor Perbankan • Sentimen Pasar • Ketidakpastian Kebijakan — Random Forest + ARIMA + Analisis LLM</div>
  </div>
  <div class="meta">
    <div>Periode Data: {meta.get('training_period', '—')}</div>
    <div>Observasi: {meta.get('n_months', '—')} bulan</div>
    <div>Generated: {meta.get('generated_at', '—')[:10]}</div>
  </div>
</div>

<!-- ===== TAB NAVIGATION ===== -->
<div class="tab-bar">
  <button class="tab-btn active" onclick="switchTab(0)">📊 Makro &amp; Inflasi</button>
  <button class="tab-btn" onclick="switchTab(1)">🏦 Perbankan &amp; Regional</button>
</div>

<!-- ================================================================ -->
<!--  PAGE 1 — MAKRO & INFLASI                                         -->
<!-- ================================================================ -->
<div class="tab-panel active" id="tab-macro">

<!-- ===== CONTROL PANEL ===== -->
<div class="controls">
  <div class="control-card">
    <h3>⚙️ Pengaturan Prediksi Dinamis</h3>
    <div class="control-row">
      <div class="control-group">
        <label>Bulan Target *</label>
        <select id="target-month">
          <option value="">Pilih bulan…</option>
        </select>
        <span class="hint">Maksimal Desember 2024</span>
      </div>
      <div class="control-group">
        <label>BI Rate (%)</label>
        <input type="number" id="param-bi-rate" placeholder="Auto (ARIMA)" step="0.25" min="0" max="10">
        <span class="hint">Opsional — isi untuk override</span>
      </div>
      <div class="control-group">
        <label>Likuiditas M2 (Miliar Rp)</label>
        <input type="number" id="param-m2" placeholder="Auto (ARIMA)" step="1000" min="0">
        <span class="hint">Opsional — jumlah uang beredar</span>
      </div>
      <div class="control-group">
        <label>Kurs USD/IDR (Rp)</label>
        <input type="number" id="param-kurs" placeholder="Auto (ARIMA)" step="100" min="0">
        <span class="hint">Opsional — nilai tukar rupiah</span>
      </div>
      <div class="control-group" style="justify-content:flex-end;">
        <div class="checkbox-group">
          <input type="checkbox" id="param-analyze" checked>
          <label for="param-analyze">Analisis LLM 🤖</label>
        </div>
        <div style="display:flex;gap:8px;margin-top:8px;">
          <button class="btn-predict" id="btn-predict" onclick="runPrediction()">
            🔍 Prediksi
          </button>
          <button class="btn-reset" onclick="resetForm()">↺ Reset</button>
        </div>
      </div>
    </div>
    <div id="status-area"></div>
  </div>
</div>

<!-- ===== LLM ANALYSIS ===== -->
<div class="analysis-section" id="analysis-section" style="display:none;">
  <div class="analysis-card" style="max-width:1440px;margin:0 auto 16px;">
    <div style="display:flex;justify-content:space-between;align-items:center;cursor:pointer" onclick="document.getElementById('analysis-content').classList.toggle('collapsed')">
      <h3>🤖 Analisis LLM — <span id="analysis-month"></span></h3>
      <span style="font-size:0.8rem;color:#888;">[Klik untuk collapse/expand]</span>
    </div>
    <div id="analysis-content"></div>
  </div>
</div>

<!-- ===== JS ERROR DISPLAY ===== -->
<div id="js-errors" style="max-width:1440px;margin:0 auto;padding:0 20px;"></div>


<!-- ===== INFLATION DASHBOARD GRID ===== -->
<div class="dashboard">
  <div class="card card-inflasi">
    <div class="card-title">📈 Inflasi: Aktual vs Prediksi</div>
    <div id="chart-inflasi-history" style="height:380px;"></div>
  </div>
  <div class="card card-sentiment">
    <div class="card-title">💬 Tren Sentimen</div>
    <div id="chart-sentiment" style="height:300px;"></div>
  </div>
  <div class="card card-birate">
    <div class="card-title">🏦 BI Rate</div>
    <div id="chart-bi-rate" style="height:300px;"></div>
  </div>
  <div class="card card-forex">
    <div class="card-title">💱 Nilai Tukar USD/IDR</div>
    <div id="chart-forex" style="height:300px;"></div>
  </div>
  <div class="card card-liquidity">
    <div class="card-title">💰 Likuiditas — Jumlah Uang Beredar (M2)</div>
    <div id="chart-liquidity" style="height:300px;"></div>
  </div>
  <div class="card card-ihk">
    <div class="card-title">📊 Indeks Harga Konsumen (IHK) — dari 10 Komoditas Pangan</div>
    <div id="chart-ihk" style="height:320px;"></div>
  </div>
  <div class="card card-features">
    <div class="card-title">🔍 Korelasi Variabel dengan Inflasi</div>
    <div id="chart-feature-importance" style="height:330px;"></div>
  </div>
  <div class="card card-metrics">
    <div class="card-title">📋 Metrik Model</div>
    <div class="metrics-grid">
      <div class="metric-box"><div class="metric-value">{metrics.get('mae', 0):.3f}%</div><div class="metric-label">MAE</div></div>
      <div class="metric-box"><div class="metric-value">{metrics.get('rmse', 0):.3f}%</div><div class="metric-label">RMSE</div></div>
      <div class="metric-box"><div class="metric-value">{metrics.get('r2', 0):.3f}</div><div class="metric-label">R² Score</div></div>
    </div>
    <div style="font-size:0.72rem;color:#a0aab4;text-align:center;">Metrik out-of-sample (Mar–Mei 2024) · inflasi riil (%) · RF 100 trees</div>
  </div>

  <div class="card card-commodities">
    <div class="card-title">🛒 Harga Komoditas Pangan: Aktual & Prediksi ARIMA</div>
    <div id="chart-commodities" style="height:400px;"></div>
  </div>

  <div class="card card-correlation">
    <div class="card-title">🔗 Korelasi Harga Komoditas vs Sentimen</div>
    <div id="chart-correlation" style="height:380px;"></div>
  </div>

  <div class="card card-comparison">
    <div class="card-title">📊 Perbandingan Model: Random Forest vs VAR — Prediksi Inflasi</div>
    <div id="chart-model-comparison" style="height:380px;"></div>
  </div>
</div>

<!-- ===== EPU & PPU SECTION ===== -->
<div class="methodology">
  <div class="methodology-card">
    <h3>🏛️ EPU & PPU — Policy Uncertainty Index</h3>
    <p><b>EPU (Economic Policy Uncertainty)</b> & <b>PPU (Political Policy Uncertainty)</b> mengukur ketidakpastian kebijakan dari proporsi berita online yang mengandung kata kunci ekonomi/politik + kebijakan + ketidakpastian. <b>Rumus:</b> <code>Index = Σ(keyword_articles / total_articles) / n_sources</code>. Referensi: Baker, Bloom & Davis (2016).</p>
  </div>
</div>

<div class="dashboard" style="grid-template-columns:1fr 1fr;grid-template-rows:auto;">
  <div class="card" style="grid-column:1;grid-row:1;">
    <div class="card-title">📈 EPU — Economic Policy Uncertainty (Bulanan)</div>
    <div id="chart-epu" style="height:400px;"></div>
  </div>
  <div class="card" style="grid-column:2;grid-row:1;">
    <div class="card-title">📉 PPU — Political Policy Uncertainty (Bulanan)</div>
    <div id="chart-ppu" style="height:400px;"></div>
  </div>
</div>

</div><!-- /tab-macro -->


<!-- ================================================================ -->
<!--  PAGE 2 — PERBANKAN & REGIONAL                                    -->
<!-- ================================================================ -->
<div class="tab-panel" id="tab-banking">

<!-- ===== BANK EVENT ANALYSIS ===== -->
<div class="methodology" style="padding-top:16px;">
  <div class="methodology-card">
    <h3>🏦 Bank Event Analysis — Hasil Analisis LLM per Bank</h3>
    <p>Data dari <b>4,422 berita</b> event perbankan Indonesia, dianalisis dengan LLM. <b>Klik bar chart</b> untuk filter event per bank. Indeks: <code>bank-event-calendar-*</code>.</p>
  </div>
</div>

<div class="dashboard" style="grid-template-columns:1fr 1fr;grid-template-rows:auto auto;">
  <div class="card" style="grid-column:1;grid-row:1;">
    <div class="card-title">🔍 Scope Category — <select id="bank-scope-select" onchange="updateBankScope()" style="padding:4px 8px;border-radius:4px;border:1px solid #ddd;font-size:0.8rem;"><option value="">Semua Bank</option></select></div>
    <div id="chart-bank-scope" style="height:380px;"></div>
  </div>
  <div class="card" style="grid-column:2;grid-row:1;">
    <div class="card-title">🥧 Program Category — <select id="bank-pie-select" onchange="updateBankPie()" style="padding:4px 8px;border-radius:4px;border:1px solid #ddd;font-size:0.8rem;"><option value="">Semua Bank</option></select></div>
    <div id="chart-bank-pie" style="height:380px;"></div>
  </div>
  <div class="card" style="grid-column:1 / -1;grid-row:2;">
    <div class="card-title">📰 Event Details — <span id="bank-event-title">Pilih bank dari dropdown</span> <span style="font-size:0.78rem;color:#888;" id="bank-event-count"></span></div>
    <div id="bank-events-container" style="max-height:420px;overflow-y:auto;"></div>
  </div>
</div>

<!-- ===== REGIONAL BANK SCORING ===== -->
<div class="methodology">
  <div class="methodology-card">
    <h3>🏦 Regional Bank Scoring — Kecocokan Bank per Kecamatan</h3>
    <p>Data <b>LLM-generated scoring</b> dari <b>1,146 kecamatan</b> di 6 provinsi (Jawa Barat, Jawa Timur, Banten, Kalimantan Timur, DIY, DKI Jakarta). Setiap kecamatan dinilai kesesuaiannya dengan <b>8 bank nasional</b> berdasarkan indikator ekonomi, sosial, infrastruktur, dan analisis social media daerah. Skor 0-100 menunjukkan tingkat kecocokan bank untuk beroperasi di kecamatan tersebut. <b>CSR Urgency Score (0-10)</b> menunjukkan urgensi program CSR. Filter bank di dropdown untuk melihat per-bank — query real-time ke Elasticsearch.</p>
  </div>
</div>

<div class="dashboard" style="grid-template-columns:1fr 1fr 1fr;grid-template-rows:auto auto;">
  <div class="card" style="grid-column:1/-1;grid-row:1;">
    <div class="card-title" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <span>📊 Regional Bank Scoring Dashboard</span>
      <span style="font-size:0.8rem;font-weight:400;color:#888;">
        Filter Bank:
        <select id="bank-score-filter" onchange="loadBankScoring()" style="padding:6px 10px;border-radius:6px;border:1.5px solid #dde;font-size:0.82rem;margin-left:6px;background:#fafbfc;">
          <option value="">Semua Bank (8)</option>
        </select>
        <span id="bank-score-status" style="margin-left:8px;font-size:0.72rem;"></span>
      </span>
    </div>
    <div class="metrics-grid" id="bank-score-kpis">
      <div class="metric-box"><div class="metric-value" id="bs-avg-score">—</div><div class="metric-label">Rata-rata Suitable Score</div></div>
      <div class="metric-box"><div class="metric-value" id="bs-avg-csr">—</div><div class="metric-label">Rata-rata CSR Urgency</div></div>
      <div class="metric-box"><div class="metric-value" id="bs-districts">—</div><div class="metric-label">Kecamatan Terjangkau</div></div>
      <div class="metric-box"><div class="metric-value" id="bs-banks">—</div><div class="metric-label">Bank</div></div>
    </div>
  </div>

  <div class="card" style="grid-column:1/3;grid-row:2;">
    <div class="card-title">📍 Top & Bottom Kecamatan — berdasarkan Suitable Score</div>
    <div id="chart-bank-score-bars" style="height:520px;"></div>
  </div>

  <div class="card" style="grid-column:3;grid-row:2;">
    <div class="card-title">🎯 Suitable Score vs CSR Urgency</div>
    <div id="chart-bank-score-scatter" style="height:520px;"></div>
  </div>
</div>

<!-- ===== BANK SCORING DETAIL PANEL ===== -->
<div id="bank-score-detail-section" style="max-width:1440px;margin:0 auto;padding:0 20px 16px;display:none;">
  <div class="analysis-card" style="background:white;border-radius:14px;box-shadow:0 1px 4px rgba(0,0,0,0.06);padding:24px 28px;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
      <h3 style="color:#1a237e;font-size:1rem;">
        📋 Detail Analisis LLM — <span id="bs-detail-title">—</span>
      </h3>
      <button onclick="closeBankScoreDetail()" style="background:#f0f2f5;color:#555;padding:6px 16px;border:none;border-radius:6px;cursor:pointer;font-size:0.82rem;">✕ Tutup</button>
    </div>
    <div id="bs-detail-content"></div>
  </div>
</div>

</div><!-- /tab-banking -->


<!-- ===== FOOTER ===== -->
<div class="footer">
  🏛️ Macro Stability Monitoring System · Random Forest + ARIMA + OpenAI ·
  Sumber Data: Social Media, Online News, BPS, Bank Indonesia
</div>

<script>
// ---- Global error display ----
window.onerror = function(msg, url, line) {{
  var el = document.getElementById('js-errors');
  if (el) el.innerHTML += '<div style=color:red>JS Error: ' + msg + ' (line ' + line + ')</div>';
  console.error('JS Error:', msg, 'at line', line);
}};

// ---- Init ----
const charts = {_escape_json(charts)};
const chartIds = [
  "chart-inflasi-history", "chart-sentiment",
  "chart-bi-rate", "chart-forex", "chart-liquidity",
  "chart-ihk", "chart-feature-importance", "chart-commodities",
  "chart-correlation", "chart-epu", "chart-ppu",
  "chart-model-comparison",
];

var _bankingInitialized = false;

function switchTab(n) {{
  document.querySelectorAll('.tab-btn').forEach(function(b, i) {{ b.classList.toggle('active', i === n); }});
  document.querySelectorAll('.tab-panel').forEach(function(p, i) {{ p.classList.toggle('active', i === n); }});
  // Resize Plotly charts in the newly visible panel
  setTimeout(function() {{
    window.dispatchEvent(new Event('resize'));
  }}, 200);
  // Lazy-init banking page charts on first visit
  if (n === 1 && !_bankingInitialized) {{
    _bankingInitialized = true;
    setTimeout(function() {{
      initBankEvents();
      initBankScoring();
    }}, 400);
  }}
}}

function renderAllCharts() {{
  var idx = 0;
  function renderNext() {{
    if (idx >= chartIds.length) return;
    var id = chartIds[idx++];
    var el = document.getElementById(id);
    if (!el || !charts[id]) {{ renderNext(); return; }}
    try {{
      Plotly.newPlot(id, charts[id].data || [], charts[id].layout || {{}}, {{
        responsive: true, displayModeBar: true,
        modeBarButtonsToRemove: ['lasso2d', 'select2d'], displaylogo: false,
      }}).then(function() {{
        console.log('OK:', id, 'traces:', (charts[id].data||[]).length);
        renderNext();
      }}).catch(function(e) {{
        console.error('FAIL:', id, e.message);
        el.innerHTML = '<div style=\"color:red;padding:20px\">⚠️ ' + e.message + '</div>';
        renderNext();
      }});
    }} catch(e) {{
      console.error('FAIL:', id, e.message);
      renderNext();
    }}
  }}
  renderNext();
}}

function updateChart(id, fig) {{
  var el = document.getElementById(id);
  if (!el || !fig) return;
  var promise = Plotly.react(id, fig.data || [], fig.layout || {{}}, {{
    responsive: true, displayModeBar: true, displaylogo: false,
  }});
  promise.catch(function(e) {{
    console.error('updateChart FAIL:', id, e.message);
    Plotly.newPlot(id, fig.data || [], fig.layout || {{}}, {{
      responsive: true, displayModeBar: true, displaylogo: false,
    }}).catch(function(e2) {{
      console.error('newPlot also FAIL:', id, e2.message);
      if (el) el.innerHTML = '<div style="color:#c0392b;padding:20px;text-align:center;font-size:0.85rem;">⚠' + '️ Chart error: ' + e2.message + '</div>';
    }});
  }});
}}

// ---- Populate month dropdown ----
(function() {{
  const sel = document.getElementById('target-month');
  const months = ['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agt','Sep','Okt','Nov','Des'];
  for (let y = 2024; y <= 2024; y++) {{
    for (let m = 3; m <= 12; m++) {{
      const mm = String(m).padStart(2, '0');
      sel.innerHTML += `<option value="${{y}}-${{mm}}">${{months[m-1]}} ${{y}}</option>`;
    }}
  }}
}})();

// ---- API call ----
async function runPrediction() {{
  const month = document.getElementById('target-month').value;
  if (!month) {{
    showStatus('Silakan pilih bulan target terlebih dahulu.', 'error');
    return;
  }}

  const biRate = document.getElementById('param-bi-rate').value;
  const m2 = document.getElementById('param-m2').value;
  const kurs = document.getElementById('param-kurs').value;
  const analyze = document.getElementById('param-analyze').checked;

  const btn = document.getElementById('btn-predict');
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span> Memproses…';
  showStatus('Menjalankan prediksi' + (analyze ? ' + analisis LLM' : '') + '…', 'loading');

  try {{
    const body = {{
      target_month: month,
      analyze: analyze,
    }};
    if (biRate) body.bi_rate = parseFloat(biRate);
    if (m2) body.economic_liquidity = parseFloat(m2);
    if (kurs) body.exchange_rate = parseFloat(kurs);

    const API_BASE = '';
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 60000);
    const resp = await fetch(API_BASE + '/api/predict', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify(body),
      signal: controller.signal,
    }});
    clearTimeout(timeoutId);

    if (!resp.ok) {{
      const err = await resp.json();
      throw new Error(err.detail || 'Gagal memproses prediksi');
    }}

    const data = await resp.json();
    const pred = data.prediction;

    var gaugeInfo = document.getElementById('gauge-info');
    if (gaugeInfo && pred) {{
      gaugeInfo.innerHTML =
        pred.target_month + ' · Prediksi: <b>' + pred.predicted_inflasi_pct.toFixed(2) + '%</b>' +
        ' &nbsp;·&nbsp; CI: [' + pred.ci_lower_pct.toFixed(2) + '%, ' + pred.ci_upper_pct.toFixed(2) + '%]';
    }}

    let varHtml = '<b>Variabel yang digunakan:</b><br>';
    for (const v of pred.variables) {{
      const badge = v.is_user_override ? '🔵 [User]' : (v.forecast_method === 'arima' ? '🟠 [ARIMA]' : '🟢 [Median]');
      varHtml += `${{badge}} ${{v.label}}: ${{v.value.toFixed(2)}}<br>`;
    }}
    showStatus(varHtml + `<br>✅ Prediksi berhasil: <b>${{pred.predicted_inflasi_pct.toFixed(2)}}%</b>`, 'success');

    if (data.analysis) {{
      document.getElementById('analysis-section').style.display = 'block';
      document.getElementById('analysis-month').textContent = pred.target_month;
      renderAnalysis(data.analysis);
    }} else {{
      document.getElementById('analysis-section').style.display = 'none';
    }}

  }} catch (e) {{
    showStatus('❌ Error: ' + e.message, 'error');
    console.error(e);
  }} finally {{
    btn.disabled = false;
    btn.innerHTML = '🔍 Prediksi';
  }}
}}

function renderAnalysis(a) {{
  const sections = [
    ['summary', '📋 Ringkasan'],
    ['impact', '⚠️ Dampak'],
    ['explanation', '📊 Penjelasan'],
    ['solution', '💡 Solusi'],
    ['implementation', '🔧 Implementasi'],
    ['public_opinion', '🗣️ Opini Publik'],
  ];

  let html = '';
  for (const [key, title] of sections) {{
    const content = (a[key] || '').trim();
    if (content) {{
      html += `<div class="analysis-section-block">
        <h4>${{title}}</h4>
        <p>${{content}}</p>
      </div>`;
    }}
  }}
  if (a.raw && !html) {{
    html = `<div class="analysis-section-block"><h4>Analisis</h4><p>${{a.raw}}</p></div>`;
  }}
  document.getElementById('analysis-content').innerHTML = html;
}}

function showStatus(msg, type) {{
  document.getElementById('status-area').innerHTML =
    `<div class="status-msg ${{type}}">${{msg}}</div>`;
}}

function resetForm() {{
  document.getElementById('target-month').value = '';
  document.getElementById('param-bi-rate').value = '';
  document.getElementById('param-m2').value = '';
  document.getElementById('param-kurs').value = '';
  document.getElementById('param-analyze').checked = true;
  document.getElementById('status-area').innerHTML = '';
  document.getElementById('analysis-section').style.display = 'none';
}}

// =====================================================================
//  PAGE 2 — BANK EVENTS (injected by generate.py)
// =====================================================================
// These functions are defined by a separate JS block injected by generate.py.
// We wrap them in initBankEvents() for lazy init.
function initBankEvents() {{
  // updateBankScope, updateBankPie, showBankEvents are defined globally
  // by the injected bank events script. We just trigger initial render.
  if (typeof updateBankPie === 'function') {{
    setTimeout(function() {{ updateBankPie(); updateBankScope(); }}, 300);
  }}
}}

// =====================================================================
//  PAGE 2 — REGIONAL BANK SCORING
// =====================================================================

const bankScoreInitial = {_bank_score_json};
var _bankScoreData = null;

async function loadBankScoring() {{
  const bank = document.getElementById('bank-score-filter').value;
  const statusEl = document.getElementById('bank-score-status');
  statusEl.textContent = '⏳ Memuat…';
  statusEl.style.color = '#856404';

  try {{
    const url = bank
      ? `/api/bank-scoring?bank_name=${{encodeURIComponent(bank)}}`
      : '/api/bank-scoring';
    const resp = await fetch(url);
    if (!resp.ok) throw new Error('API error: ' + resp.status);
    const data = await resp.json();
    _bankScoreData = data;
    renderBankScoring(data);
    closeBankScoreDetail();
    statusEl.textContent = '✅ ' + data.kpi.filtered_bank;
    statusEl.style.color = '#155724';
  }} catch (e) {{
    console.error('Bank scoring error:', e);
    statusEl.textContent = '❌ Gagal memuat';
    statusEl.style.color = '#721c24';
  }}
}}

function renderBankScoring(data) {{
  try {{
    var avgScore = document.getElementById('bs-avg-score');
    var avgCsr = document.getElementById('bs-avg-csr');
    var districts = document.getElementById('bs-districts');
    var banks = document.getElementById('bs-banks');
    if (avgScore) avgScore.textContent = data.kpi.avg_suitable_score;
    if (avgCsr) avgCsr.textContent = data.kpi.avg_csr_urgency;
    if (districts) districts.textContent = data.kpi.total_districts;
    if (banks) banks.textContent = data.kpi.filtered_bank;

    const sel = document.getElementById('bank-score-filter');
    if (sel && sel.options.length <= 1 && data.bank_list && data.bank_list.length > 0) {{
      data.bank_list.forEach(function(b) {{
        sel.innerHTML += '<option value="' + b.full.replace(/"/g, '&quot;') + '">' + b.short + '</option>';
      }});
    }}

    var barsFig = buildBankScoreBars(data);
    var scatterFig = buildBankScoreScatter(data);
    if (barsFig) updateChart('chart-bank-score-bars', barsFig);
    if (scatterFig) updateChart('chart-bank-score-scatter', scatterFig);

    setTimeout(function() {{ attachBankClickHandlers(); }}, 600);
  }} catch(e) {{
    console.error('renderBankScoring error:', e.message);
  }}
}}

function attachBankClickHandlers() {{
  var barsEl = document.getElementById('chart-bank-score-bars');
  var scatterEl = document.getElementById('chart-bank-score-scatter');

  barsEl.removeAllListeners && barsEl.removeAllListeners('plotly_click');
  scatterEl.removeAllListeners && scatterEl.removeAllListeners('plotly_click');

  barsEl.on('plotly_click', function(evt) {{
    if (!evt || !evt.points || evt.points.length === 0) return;
    var pt = evt.points[0];
    if (pt.customdata && pt.customdata.length >= 2) {{
      loadBankScoreDetail(pt.customdata[0], pt.customdata[1]);
    }}
  }});

  scatterEl.on('plotly_click', function(evt) {{
    if (!evt || !evt.points || evt.points.length === 0) return;
    var pt = evt.points[0];
    if (pt.customdata && pt.customdata.length >= 2) {{
      loadBankScoreDetail(pt.customdata[0], pt.customdata[1]);
    }}
  }});
}}

async function loadBankScoreDetail(districtCode, bankName) {{
  var section = document.getElementById('bank-score-detail-section');
  var content = document.getElementById('bs-detail-content');
  var title = document.getElementById('bs-detail-title');

  section.style.display = 'block';
  content.innerHTML = '<div class="status-msg loading">⏳ Memuat detail analisis LLM…</div>';
  title.textContent = 'District ' + districtCode + (bankName ? ' — loading…' : '');

  try {{
    var params = 'district_code=' + encodeURIComponent(districtCode);
    if (bankName) params += '&bank_name=' + encodeURIComponent(bankName);
    var resp = await fetch('/api/bank-scoring/detail?' + params);
    if (!resp.ok) throw new Error('Detail not found (HTTP ' + resp.status + ')');
    var detail = await resp.json();
    renderBankScoreDetail(detail);
  }} catch (e) {{
    content.innerHTML = '<div class="status-msg error">❌ Gagal memuat detail: ' + e.message + '</div>';
    console.error('Detail error:', e);
  }}
}}

function renderBankScoreDetail(d) {{
  var title = document.getElementById('bs-detail-title');
  title.textContent = (d.district_name || '?') + ', ' + (d.region_name || '') + ', ' + (d.province_name || '') +
    ' — ' + (d.bank_short || d.bank_name || '');
  title.style.fontSize = '1rem';

  var content = document.getElementById('bs-detail-content');

  var sections = [];
  if (d.suitable_score) {{
    sections.push(['📊 Skor', '<b>Suitable Score:</b> ' + d.suitable_score + ' &nbsp;|&nbsp; <b>CSR Urgency:</b> ' + d.csr_urgency_score]);
  }}
  if (d.suitable_explanation) sections.push(['📝 Penjelasan Kecocokan (Suitable Explanation)', d.suitable_explanation]);
  if (d.bank_profiling) sections.push(['🏦 Profil Bank', d.bank_profiling]);
  if (d.bank_product_recommendation) sections.push(['💳 Rekomendasi Produk Bank', d.bank_product_recommendation]);
  if (d.bank_recommendation) sections.push(['🎯 Rekomendasi Strategis Bank', d.bank_recommendation]);
  if (d.region_economy_indicator) sections.push(['💰 Indikator Ekonomi Daerah', d.region_economy_indicator]);
  if (d.region_social_indicator) sections.push(['👥 Indikator Sosial Daerah', d.region_social_indicator]);
  if (d.region_infrastructure_indicator) sections.push(['🏗️ Indikator Infrastruktur Daerah', d.region_infrastructure_indicator]);
  if (d.region_socmed_analysis) sections.push(['📱 Analisis Social Media Daerah', d.region_socmed_analysis]);
  if (d.csr_recommendation) sections.push(['🤝 Rekomendasi Program CSR', d.csr_recommendation]);
  if (d.statistic_context_parsed && d.statistic_context_parsed.length > 0) {{
    var statsHtml = '<table style="width:100%;border-collapse:collapse;font-size:0.82rem;">';
    statsHtml += '<tr style="background:#f0f2f5;"><th style="padding:6px 10px;text-align:left;">District</th><th style="padding:6px 10px;text-align:left;">Kategori</th><th style="padding:6px 10px;text-align:left;">Nilai</th></tr>';
    for (var i = 0; i < Math.min(d.statistic_context_parsed.length, 30); i++) {{
      var row = d.statistic_context_parsed[i];
      statsHtml += '<tr><td style="padding:4px 10px;">' + (row.district || '') + '</td><td style="padding:4px 10px;">' + (row.category || '') + '</td><td style="padding:4px 10px;">' + (row.value || '') + '</td></tr>';
    }}
    statsHtml += '</table>';
    sections.push(['📈 Statistik Demografi', statsHtml]);
  }}

  if (sections.length === 0) {{
    content.innerHTML = '<div class="status-msg error">Tidak ada data detail untuk district ini.</div>';
    return;
  }}

  var html = '';
  for (var s = 0; s < sections.length; s++) {{
    var secTitle = sections[s][0];
    var body = sections[s][1];
    var collapsed = s > 3 ? ' collapsed' : '';
    var chevron = s > 3 ? ' ▸' : ' ▾';
    html += '<div class=\"analysis-section-block\" style=\"margin-bottom:10px;\">';
    html += '<h4 class=\"bs-detail-header\" style=\"cursor:pointer;margin-bottom:4px;\">' + chevron + ' ' + secTitle + '</h4>';
    html += '<div class=\"bs-detail-body' + collapsed + '\" style=\"font-size:0.85rem;color:#444;line-height:1.7;white-space:pre-wrap;\">' + body + '</div>';
    html += '</div>';
  }}
  content.innerHTML = html;

  // Attach click handlers via DOM (avoids inline onclick quoting issues)
  var headers = content.querySelectorAll('.bs-detail-header');
  headers.forEach(function(hdr) {{
    hdr.addEventListener('click', function() {{
      var body = this.nextElementSibling;
      if (body) {{
        body.classList.toggle('collapsed');
        var txt = this.textContent;
        if (body.classList.contains('collapsed')) {{
          this.textContent = txt.replace('▾', '▸');
        }} else {{
          this.textContent = txt.replace('▸', '▾');
        }}
      }}
    }});
  }});

  document.getElementById('bank-score-detail-section').scrollIntoView({{ behavior: 'smooth', block: 'start' }});
}}

function closeBankScoreDetail() {{
  document.getElementById('bank-score-detail-section').style.display = 'none';
  document.getElementById('bs-detail-content').innerHTML = '';
}}

// ---- Client-side chart builders ----

function buildBankScoreBars(data) {{
  const top = data.top_districts || [];
  const bottom = data.bottom_districts || [];

  const allDistricts = bottom.concat(top);
  const yLabels = allDistricts.map(function(d) {{
    return (d.district_name || '?') + ', ' + (d.region_name || '');
  }});
  const scores = allDistricts.map(function(d) {{ return d.suitable_score; }});
  const hoverText = allDistricts.map(function(d) {{
    return '<b>' + (d.district_name || '?') + '</b><br>' +
      (d.region_name || '') + ', ' + (d.province_name || '') + '<br>' +
      'Suitable: ' + d.suitable_score + '<br>' +
      'CSR Urgency: ' + d.csr_urgency;
  }});

  const colors = scores.map(function(s) {{
    if (s >= 80) return '#27ae60';
    if (s >= 60) return '#2ecc71';
    if (s >= 40) return '#f39c12';
    if (s >= 20) return '#e67e22';
    return '#e74c3c';
  }});

  const customData = allDistricts.map(function(d) {{
    return [d.district_code || 0, d.bank_name || ''];
  }});

  const trace = {{
    type: 'bar',
    x: scores,
    y: yLabels,
    orientation: 'h',
    marker: {{ color: colors, line: {{ color: 'rgba(0,0,0,0.1)', width: 0.5 }} }},
    text: scores.map(function(s) {{ return String(s); }}),
    textposition: 'outside',
    textfont: {{ size: 10, color: '#555' }},
    hovertext: hoverText.map(function(h) {{ return h + '<br><i>🖱️ Klik untuk detail</i>'; }}),
    hoverinfo: 'text',
    customdata: customData,
  }};

  const layout = {{
    template: 'plotly_white',
    margin: {{ l: 180, r: 40, t: 10, b: 40 }},
    font: {{ family: 'Inter, system-ui, sans-serif', size: 11 }},
    xaxis: {{ title: 'Suitable Score', range: [0, 105], gridcolor: 'rgba(128,128,128,0.1)' }},
    yaxis: {{ automargin: true }},
    shapes: [
      {{ type: 'line', x0: 50, x1: 50, y0: -0.5, y1: allDistricts.length - 0.5,
         line: {{ color: 'rgba(0,0,0,0.2)', width: 1, dash: 'dash' }}, layer: 'below' }}
    ],
    annotations: [
      {{ x: 0.02, y: 0.98, xref: 'paper', yref: 'paper',
         text: allDistricts.length + ' districts', showarrow: false,
         font: {{ size: 10, color: '#888' }}, xanchor: 'left', yanchor: 'top' }}
    ],
  }};

  return {{ data: [trace], layout: layout }};
}}

function buildBankScoreScatter(data) {{
  const points = data.scatter_data || [];
  if (points.length === 0) return {{ data: [], layout: {{}} }};

  const provinces = [...new Set(points.map(function(p) {{ return p.province; }}))];
  const colorMap = {{
    'JAWA BARAT': '#1f77b4',
    'JAWA TIMUR': '#ff7f0e',
    'BANTEN': '#2ca02c',
    'KALIMANTAN TIMUR': '#d62728',
    'DAERAH ISTIMEWA YOGYAKARTA': '#9467bd',
    'DKI JAKARTA': '#8c564b',
  }};

  const traces = provinces.map(function(prov) {{
    const subset = points.filter(function(p) {{ return p.province === prov; }});
    return {{
      type: 'scatter',
      mode: 'markers',
      name: prov,
      x: subset.map(function(p) {{ return p.suitable_score; }}),
      y: subset.map(function(p) {{ return p.csr_urgency; }}),
      marker: {{
        color: colorMap[prov] || '#999',
        size: 7,
        opacity: 0.6,
        line: {{ color: 'rgba(0,0,0,0.2)', width: 0.5 }},
      }},
      hovertext: subset.map(function(p) {{
        return '<b>' + (p.district || '?') + '</b><br>' +
          (p.region || '') + ', ' + (p.province || '') + '<br>' +
          'Bank: ' + (p.bank || '') + '<br>' +
          'Suitable: ' + p.suitable_score + ' | CSR Urgency: ' + p.csr_urgency +
          '<br><i>🖱️ Klik untuk detail</i>';
      }}),
      hoverinfo: 'text',
      customdata: subset.map(function(p) {{
        return [p.district_code || 0, p.bank_full || ''];
      }}),
    }};
  }});

  const layout = {{
    template: 'plotly_white',
    margin: {{ l: 50, r: 20, t: 10, b: 50 }},
    font: {{ family: 'Inter, system-ui, sans-serif', size: 11 }},
    xaxis: {{ title: 'Suitable Score', gridcolor: 'rgba(128,128,128,0.1)' }},
    yaxis: {{ title: 'CSR Urgency Score', gridcolor: 'rgba(128,128,128,0.1)' }},
    legend: {{ orientation: 'h', yanchor: 'bottom', y: 1.02, x: 0, font: {{ size: 9 }} }},
    hovermode: 'closest',
  }};

  return {{ data: traces, layout: layout }};
}}

function initBankScoring() {{
  // Delayed init — called when tab 2 is first opened
  setTimeout(function() {{
    if (bankScoreInitial && Object.keys(bankScoreInitial).length > 0) {{
      try {{
        renderBankScoring(bankScoreInitial);
      }} catch(e) {{
        console.log('Bank scoring init preload error:', e.message);
      }}
    }}
    loadBankScoring();
  }}, 500);
}}

// ---- Boot sequence ----
renderAllCharts();
// Banking page is lazy-initialized when user clicks tab 2

</script>
</body>
</html>"""
