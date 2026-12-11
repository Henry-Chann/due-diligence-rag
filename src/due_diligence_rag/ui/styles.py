"""Portfolio visual layer for the Streamlit workspace."""

from __future__ import annotations

import html
import re

import streamlit as st

PRODUCT_NAME = "Due Diligence"
PRODUCT_TAGLINE = "Local PDF RAG with versioned libraries and cited answers."

_CHIP_TONES = {
    "ready": ("#3DDC97", "rgba(61, 220, 151, 0.14)"),
    "success": ("#3DDC97", "rgba(61, 220, 151, 0.14)"),
    "queued": ("#8B949E", "rgba(139, 148, 158, 0.16)"),
    "processing": ("#58A6FF", "rgba(88, 166, 255, 0.14)"),
    "failed": ("#F85149", "rgba(248, 81, 73, 0.14)"),
    "interrupted": ("#D29922", "rgba(210, 153, 34, 0.16)"),
    "neutral": ("#8B949E", "rgba(139, 148, 158, 0.16)"),
    "info": ("#58A6FF", "rgba(88, 166, 255, 0.14)"),
    "warn": ("#D29922", "rgba(210, 153, 34, 0.16)"),
}

_STATE_TONE = {
    "ready": "ready",
    "indexed": "ready",
    "complete": "ready",
    "completed": "ready",
    "queued": "queued",
    "validating": "processing",
    "parsing / chunking": "processing",
    "indexing": "processing",
    "failed": "failed",
    "interrupted": "interrupted",
}


def _escape(value: str) -> str:
    return html.escape(value, quote=True)


def inject_styles() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=Instrument+Serif:ital@0;1&display=swap');

html, body, [class*="css"] {
  font-family: "DM Sans", "Segoe UI", sans-serif;
}

.stApp {
  background:
    radial-gradient(1200px 500px at 12% -10%, rgba(61, 220, 151, 0.10), transparent 55%),
    radial-gradient(900px 420px at 100% 0%, rgba(88, 166, 255, 0.08), transparent 50%),
    #0E1117;
}

[data-testid="stHeader"] {
  background: rgba(14, 17, 23, 0.72);
  backdrop-filter: blur(8px);
}

[data-testid="stToolbar"] {
  visibility: hidden;
  height: 0;
}

[data-testid="stSidebar"] {
  background:
    linear-gradient(180deg, rgba(61, 220, 151, 0.08) 0%, transparent 28%),
    #0B0E13;
  border-right: 1px solid rgba(61, 220, 151, 0.18);
}

[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.1rem;
}

.block-container {
  padding-top: 1.6rem;
  padding-bottom: 2.5rem;
  max-width: 1400px;
}

h1, h2, h3 {
  font-family: "Instrument Serif", Georgia, serif !important;
  letter-spacing: 0.01em;
  font-weight: 400 !important;
}

div[data-testid="stForm"] {
  background: rgba(22, 27, 34, 0.72);
  border: 1px solid rgba(230, 237, 243, 0.08);
  border-radius: 14px;
  padding: 1rem 1.1rem 0.35rem;
}

div[data-testid="stDataFrame"] {
  border: 1px solid rgba(230, 237, 243, 0.08);
  border-radius: 12px;
  overflow: hidden;
}

.dd-brand {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
  margin-bottom: 1.1rem;
}

.dd-brand-mark {
  font-family: "Instrument Serif", Georgia, serif;
  font-size: 1.55rem;
  line-height: 1.15;
  color: #E6EDF3;
}

.dd-brand-mark span {
  color: #3DDC97;
}

.dd-brand-sub {
  font-size: 0.78rem;
  color: #8B949E;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}

.dd-identity {
  background: rgba(22, 27, 34, 0.9);
  border: 1px solid rgba(230, 237, 243, 0.08);
  border-radius: 12px;
  padding: 0.75rem 0.85rem;
  margin-bottom: 0.85rem;
}

.dd-identity-name {
  font-weight: 600;
  color: #E6EDF3;
  font-size: 0.95rem;
}

.dd-identity-meta {
  color: #8B949E;
  font-size: 0.8rem;
  margin-top: 0.15rem;
}

.dd-hero {
  text-align: center;
  max-width: 520px;
  margin: 4.5rem auto 1.5rem;
  padding: 1.75rem 1.25rem 0.25rem;
}

.dd-hero h1 {
  font-family: "Instrument Serif", Georgia, serif;
  font-size: 2.75rem;
  font-weight: 400;
  margin: 0 0 0.55rem;
  color: #E6EDF3;
}

.dd-hero h1 span {
  color: #3DDC97;
}

.dd-hero p {
  margin: 0 auto;
  max-width: 28rem;
  color: #8B949E;
  font-size: 1.02rem;
  line-height: 1.45;
}

.dd-page-header {
  margin: 0 0 1.15rem;
  padding-bottom: 0.85rem;
  border-bottom: 1px solid rgba(230, 237, 243, 0.08);
}

.dd-page-header h1 {
  font-family: "Instrument Serif", Georgia, serif;
  font-size: 2.1rem;
  margin: 0 0 0.35rem;
  color: #E6EDF3;
  font-weight: 400;
}

.dd-page-header p {
  margin: 0;
  color: #8B949E;
  font-size: 0.95rem;
}

.dd-panel-header {
  margin: 0 0 0.85rem;
}

.dd-panel-header h3 {
  font-family: "Instrument Serif", Georgia, serif;
  font-size: 1.45rem;
  margin: 0 0 0.2rem;
  color: #E6EDF3;
  font-weight: 400;
}

.dd-panel-header p {
  margin: 0;
  color: #8B949E;
  font-size: 0.86rem;
}

.dd-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.18rem 0.55rem;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.03em;
  text-transform: uppercase;
  border: 1px solid currentColor;
  line-height: 1.2;
  white-space: nowrap;
}

.dd-chip::before {
  content: "";
  width: 0.4rem;
  height: 0.4rem;
  border-radius: 50%;
  background: currentColor;
}

.dd-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin: 0 0 0.75rem;
}

.dd-answer {
  background: linear-gradient(160deg, rgba(61, 220, 151, 0.10), rgba(22, 27, 34, 0.85));
  border: 1px solid rgba(61, 220, 151, 0.28);
  border-radius: 14px;
  padding: 1rem 1.1rem;
  margin: 0.55rem 0 0.35rem;
  color: #E6EDF3;
  white-space: pre-wrap;
  line-height: 1.55;
  font-size: 0.98rem;
}

.dd-query {
  color: #8B949E;
  font-size: 0.88rem;
  margin: 0.35rem 0 0.15rem;
}

.dd-query strong {
  color: #C9D1D9;
  font-weight: 500;
}

.dd-source {
  background: rgba(22, 27, 34, 0.9);
  border: 1px solid rgba(230, 237, 243, 0.08);
  border-left: 3px solid #3DDC97;
  border-radius: 12px;
  padding: 0.85rem 1rem;
  margin: 0.65rem 0 0.35rem;
}

.dd-source-title {
  font-weight: 600;
  color: #E6EDF3;
  margin: 0 0 0.25rem;
  font-size: 0.95rem;
}

.dd-source-meta {
  color: #8B949E;
  font-size: 0.8rem;
  margin: 0 0 0.45rem;
}

.dd-source-headings {
  color: #C9D1D9;
  font-size: 0.84rem;
  margin: 0 0 0.45rem;
}

.dd-source-body {
  color: #E6EDF3;
  white-space: pre-wrap;
  font-size: 0.9rem;
  line-height: 1.45;
  margin: 0;
}

.dd-status-ok {
  display: inline-block;
  margin: 0.35rem 0 0.75rem;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def brand_mark(*, compact: bool = False) -> str:
    subtitle = "Workspace" if compact else "Document intelligence"
    return (
        '<div class="dd-brand">'
        f'<div class="dd-brand-mark">Due <span>Diligence</span></div>'
        f'<div class="dd-brand-sub">{_escape(subtitle)}</div>'
        "</div>"
    )


def identity_strip(username: str, grade: str) -> str:
    return (
        '<div class="dd-identity">'
        f'<div class="dd-identity-name">{_escape(username)}</div>'
        f'<div class="dd-identity-meta">{_escape(grade)}</div>'
        "</div>"
    )


def hero_block(title: str = PRODUCT_NAME, tagline: str = PRODUCT_TAGLINE) -> str:
    parts = title.split(" ", 1)
    if len(parts) == 2:
        heading = f"{_escape(parts[0])} <span>{_escape(parts[1])}</span>"
    else:
        heading = _escape(title)
    return (
        '<div class="dd-hero">'
        f"<h1>{heading}</h1>"
        f"<p>{_escape(tagline)}</p>"
        "</div>"
    )


def page_header(title: str, subtitle: str) -> str:
    return (
        '<div class="dd-page-header">'
        f"<h1>{_escape(title)}</h1>"
        f"<p>{_escape(subtitle)}</p>"
        "</div>"
    )


def panel_header(title: str, subtitle: str) -> str:
    return (
        '<div class="dd-panel-header">'
        f"<h3>{_escape(title)}</h3>"
        f"<p>{_escape(subtitle)}</p>"
        "</div>"
    )


def chip(label: str, tone: str = "neutral") -> str:
    color, background = _CHIP_TONES.get(tone, _CHIP_TONES["neutral"])
    return (
        f'<span class="dd-chip" style="color:{color};background:{background};">'
        f"{_escape(label)}"
        "</span>"
    )


def status_tone(state: str | None) -> str:
    if not state:
        return "neutral"
    key = state.strip().lower()
    return _STATE_TONE.get(key, "processing" if "/" in key else "neutral")


def format_status_label(state: str | None) -> str:
    if not state:
        return "—"
    cleaned = re.sub(r"\s+", " ", state.strip())
    tone = status_tone(cleaned)
    markers = {
        "ready": "●",
        "queued": "○",
        "processing": "◉",
        "failed": "✕",
        "interrupted": "!",
        "neutral": "·",
    }
    marker = markers.get(tone, "·")
    return f"{marker} {cleaned}"


def status_legend() -> str:
    items = [
        ("Ready", "ready"),
        ("Queued", "queued"),
        ("Processing", "processing"),
        ("Failed", "failed"),
        ("Interrupted", "interrupted"),
    ]
    chips = "".join(chip(label, tone) for label, tone in items)
    return f'<div class="dd-legend">{chips}</div>'


def answer_block(text: str) -> str:
    return f'<div class="dd-answer">{_escape(text)}</div>'


def query_label(text: str) -> str:
    return (
        '<div class="dd-query">Question · '
        f"<strong>{_escape(text)}</strong></div>"
    )


def source_card(
    *,
    title: str,
    meta: str,
    headings: str | None,
    body: str,
) -> str:
    headings_html = (
        f'<div class="dd-source-headings">{_escape(headings)}</div>'
        if headings
        else ""
    )
    return (
        '<div class="dd-source">'
        f'<div class="dd-source-title">{_escape(title)}</div>'
        f'<div class="dd-source-meta">{_escape(meta)}</div>'
        f"{headings_html}"
        f'<div class="dd-source-body">{_escape(body)}</div>'
        "</div>"
    )
