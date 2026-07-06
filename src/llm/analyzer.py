"""
LLM-powered macro-economic analysis using OpenAI + prompt templates.

Reads prompt templates from ``prompts/prompt.json`` and injects prediction
context to produce an expert analysis in Indonesian.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Load prompt templates once
_PROMPTS_PATH = Path(__file__).resolve().parent.parent.parent / "prompts" / "prompt.json"
with open(_PROMPTS_PATH, encoding="utf-8") as fh:
    _PROMPTS: dict = json.load(fh)


def _get_openai_client() -> Any:
    """Lazy-init OpenAI client from .env file."""
    from openai import OpenAI
    from dotenv import load_dotenv

    # Load .env from project root
    env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    load_dotenv(env_path)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in .env file")

    return OpenAI(api_key=api_key)


def _determine_change(
    current: float,
    previous: float,
    param_name: str,
) -> str:
    """Determine if a parameter increased, decreased, or stayed flat."""
    if previous == 0:
        return "peningkatan" if current > 0 else "tetap"
    pct_change = (current - previous) / abs(previous)
    if pct_change > 0.01:
        return "peningkatan"
    elif pct_change < -0.01:
        return "penurunan"
    return "tetap"


def _build_param_analysis(
    param_name: str,
    param_label: str,
    current_val: float,
    prev_val: float,
    l2_norms: dict[str, float],
) -> dict[str, str]:
    """Build the analysis context for a single parameter."""
    change = _determine_change(current_val, prev_val, param_name)

    # Map param_name to the prompt.json key
    prompt_key_map = {
        "bi_rate": "bi_rate",
        "likuiditas_m2": "economic_liquidity",
        "kurs_usd_idr": "exchange_rate",
    }
    key = prompt_key_map.get(param_name, param_name)

    # Get the impact description
    param_var = _PROMPTS.get("param_variable", {}).get(key, {})
    impact_desc = param_var.get(change, f"Dampak perubahan {param_label} terhadap inflasi.")

    # Get BI reference
    ref_map = {
        "bi_rate": "bi rate",
        "likuiditas_m2": "economic liquidity",
        "kurs_usd_idr": "exchange rate",
    }
    ref_key = ref_map.get(param_name, key)
    provision = _PROMPTS.get("reference_bi", {}).get(ref_key, "")

    return {
        "param_name": param_label,
        "change": change,
        "impact": impact_desc,
        "provision": provision,
        "current_val": current_val,
        "prev_val": prev_val,
    }


def analyze_inflation(
    target_month: str,
    predicted_inflasi: float,
    inflasi_previous: float,
    user_params: dict[str, float | None],
    var_forecasts: dict[str, float],
    l2_norms: dict[str, float],
    *,
    user_context: str = "",
    model: str | None = None,
) -> dict[str, str]:
    """Run LLM analysis on the inflation prediction.

    Parameters
    ----------
    target_month : str
        Target prediction month (e.g. "2024-08").
    predicted_inflasi : float
        Predicted inflation rate in real %.
    inflasi_previous : float
        Previous month's actual inflation rate.
    user_params : dict
        User-provided parameter overrides (may be empty or partial).
    var_forecasts : dict
        All variable values for the target month (real scale).
    l2_norms : dict
        L2 normalization parameters (for context if needed).
    user_context : str
        Optional additional context from the user.
    model : str or None
        OpenAI model override.

    Returns
    -------
    dict with keys: summary, impact, explanation, solution, implementation, public_opinion
    """
    client = _get_openai_client()
    model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # ---- Determine primary parameter of interest ----
    # The param that the user explicitly provided or the one with biggest change
    primary_param = None
    param_analyses: dict[str, dict] = {}

    param_meta = [
        ("bi_rate", "BI Rate", "bi_rate"),
        ("likuiditas_m2", "Economic Liquidity (M2)", "likuiditas_m2"),
        ("kurs_usd_idr", "Exchange Rate (USD/IDR)", "kurs_usd_idr"),
    ]

    for col, label, norm_key in param_meta:
        raw_val = user_params.get(col)
        if raw_val is None:
            raw_val = var_forecasts.get(col, 0)
        if raw_val is None:
            raw_val = 0
        current = float(raw_val)
        prev_val = var_forecasts.get(f"{col}_prev", current)
        if prev_val is None:
            prev_val = current
        prev = float(prev_val)
        param_analyses[col] = _build_param_analysis(col, label, current, prev, l2_norms)
        if col in user_params and user_params[col] is not None:
            primary_param = col

    if primary_param is None:
        # Fall back to the param with the biggest absolute change
        primary_param = max(
            param_analyses,
            key=lambda k: abs(param_analyses[k]["current_val"] - param_analyses[k]["prev_val"]),
        )

    primary = param_analyses[primary_param]

    # ---- Build template variables ----
    # Determine inflasi direction
    inflasi_change = "meningkat" if predicted_inflasi > inflasi_previous else "menurun" if predicted_inflasi < inflasi_previous else "tetap"

    # Build result_param string
    result_param_parts = []
    for col, analysis in param_analyses.items():
        result_param_parts.append(
            f"- {analysis['param_name']}: {analysis['current_val']:.2f} "
            f"(sebelumnya: {analysis['prev_val']:.2f}, {analysis['change']})"
        )
    result_param = "\n".join(result_param_parts)

    # Build result_impact string
    result_impact = f"Prediksi inflasi untuk {target_month} adalah **{predicted_inflasi:.2f}%**, "
    result_impact += f"{inflasi_change} dari bulan sebelumnya ({inflasi_previous:.2f}%).\n\n"
    result_impact += f"Dampak dari perubahan {primary['param_name']}:\n{primary['impact']}"

    # Use the VAA agent prompt (most comprehensive)
    vaa = _PROMPTS.get("vaa", {})
    system_msg = vaa.get("system_message", "")

    # Fill template variables
    system_msg = system_msg.replace("{param}", primary["param_name"])
    system_msg = system_msg.replace("{output_inflasi}", f"{inflasi_change} menjadi {predicted_inflasi:.2f}%")
    system_msg = system_msg.replace("{result_param}", result_param)
    system_msg = system_msg.replace("{result_impact}", result_impact)
    system_msg = system_msg.replace("{user}", "Bank Indonesia")
    system_msg = system_msg.replace("{provision}", primary["provision"])

    # Human message with context
    human_msg = vaa.get("human_message", "here is the data, analyze the content of the text with the reference:")
    context_lines = [
        f"Target Bulan: {target_month}",
        f"Prediksi Inflasi: {predicted_inflasi:.2f}%",
        f"Inflasi Bulan Sebelumnya: {inflasi_previous:.2f}%",
        f"Arah: {inflasi_change}",
        "",
        "Nilai Variabel:",
    ]
    for col, analysis in param_analyses.items():
        context_lines.append(f"  {analysis['param_name']}: {analysis['current_val']:.4f}")
    if user_context:
        context_lines.append(f"\nKonteks Tambahan: {user_context}")

    full_context = "\n".join(context_lines)

    # ---- Call OpenAI ----
    logger.info("Calling OpenAI (%s) for inflation analysis…", model)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": f"{human_msg}\n\n{full_context}"},
            ],
            temperature=0.7,
            max_tokens=1500,
        )
        raw = response.choices[0].message.content
        logger.info("LLM response received (%d chars)", len(raw) if raw else 0)
    except Exception as e:
        logger.error("OpenAI call failed: %s", e)
        raw = f"**Error:** Gagal menghubungi OpenAI API: {e}"

    # Parse structured sections from the response
    return _parse_llm_response(raw or "", primary["param_name"], predicted_inflasi, inflasi_change)


def _parse_llm_response(
    raw: str,
    param_name: str,
    predicted_inflasi: float,
    inflasi_change: str,
) -> dict[str, str]:
    """Extract structured sections from the LLM response."""
    sections = {
        "summary": "",
        "impact": "",
        "explanation": "",
        "solution": "",
        "implementation": "",
        "public_opinion": "",
        "raw": raw,
    }

    current_section = None
    for line in raw.split("\n"):
        line_stripped = line.strip()
        if not line_stripped:
            continue
        upper = line_stripped.upper()

        # Match heading patterns: **SUMMARY**:, SUMMARY, **Summary:**, etc.
        # Also capture content after heading on same line
        heading = None
        for keyword, section in [
            ("SUMMARY", "summary"), ("RINGKASAN", "summary"),
            ("IMPACT", "impact"), ("DAMPAK", "impact"),
            ("EXPLANATION", "explanation"), ("PENJELASAN", "explanation"),
            ("SOLUTION", "solution"), ("SOLUSI", "solution"),
            ("IMPLEMENTATION", "implementation"), ("IMPLEMENTASI", "implementation"),
            ("PUBLIC OPINION", "public_opinion"), ("PUBLIK OPINION", "public_opinion"),
            ("OPINI PUBLIK", "public_opinion"),
        ]:
            clean = upper.replace("*", "").strip()
            if clean.startswith(keyword):
                heading = keyword
                current_section = section
                # Extract content after the heading on the same line
                # Find where the actual heading ends
                idx = upper.find(keyword)
                content_start = idx + len(keyword)
                # Skip past ": " or ":*" or " - "
                remaining = line_stripped[content_start:].strip()
                while remaining and remaining[0] in ":* -.":
                    remaining = remaining[1:].strip()
                if remaining:
                    sections[current_section] += remaining + "\n"
                break

        if heading is None and current_section:
            sections[current_section] += line_stripped + "\n"

    # If nothing was parsed, put everything in summary
    if not any(sections[k] for k in sections if k != "raw"):
        sections["summary"] = raw

    for key in sections:
        if key != "raw":
            sections[key] = sections[key].strip()

    return sections
