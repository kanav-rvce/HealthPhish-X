"""HealthPhish X — Streamlit demo.   Run:  streamlit run app.py"""
from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="HealthPhish X",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (dark theme) ────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Hide Streamlit chrome ── */
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #1e40af 0%, #0369a1 100%);
    border-radius: 14px;
    padding: 2rem 2.4rem 1.6rem 2.4rem;
    margin-bottom: 1.6rem;
    color: #ffffff;
}
.hero h1 { margin: 0 0 .3rem 0; font-size: 1.9rem; font-weight: 700; letter-spacing: -.4px; }
.hero p  { margin: 0; font-size: .9rem; opacity: .82; }

/* ── Cards ── */
.card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 1.3rem 1.5rem;
    margin-bottom: .8rem;
}
.card-label {
    font-size: .72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .09em;
    color: #94a3b8;
    margin-bottom: .5rem;
}

/* ── Risk score number ── */
.score-low    { font-size: 2.6rem; font-weight: 800; color: #4ade80; line-height:1; }
.score-medium { font-size: 2.6rem; font-weight: 800; color: #fbbf24; line-height:1; }
.score-high   { font-size: 2.6rem; font-weight: 800; color: #f87171; line-height:1; }

/* ── Gauge bar ── */
.gauge-bg {
    background: #334155;
    border-radius: 99px;
    height: 10px;
    margin: .6rem 0 .8rem 0;
    overflow: hidden;
}
.gauge-low    { height:10px; border-radius:99px; background: linear-gradient(90deg,#166534,#4ade80); }
.gauge-medium { height:10px; border-radius:99px; background: linear-gradient(90deg,#92400e,#fbbf24); }
.gauge-high   { height:10px; border-radius:99px; background: linear-gradient(90deg,#991b1b,#f87171); }

/* ── Verdict pill ── */
.pill {
    display: inline-block;
    padding: .28rem .85rem;
    border-radius: 99px;
    font-size: .78rem;
    font-weight: 700;
    margin-top: .4rem;
    margin-bottom: .6rem;
}
.pill-low    { background: #14532d; color: #86efac; }
.pill-medium { background: #78350f; color: #fde68a; }
.pill-high   { background: #7f1d1d; color: #fca5a5; }

/* ── Domain badge ── */
.domain-badge {
    display: inline-block;
    background: #0f172a;
    color: #7dd3fc;
    border: 1px solid #1e40af;
    border-radius: 6px;
    padding: .18rem .55rem;
    font-size: .76rem;
    font-family: monospace;
    font-weight: 600;
    margin-top: .4rem;
}

/* ── Flag items ── */
.flag-red {
    display: block;
    background: #1c0a0a;
    border-left: 3px solid #f87171;
    border-radius: 0 8px 8px 0;
    padding: .4rem .75rem;
    margin-bottom: .35rem;
    font-size: .82rem;
    color: #fca5a5;
    line-height: 1.4;
}
.flag-green {
    display: block;
    background: #052e16;
    border-left: 3px solid #4ade80;
    border-radius: 0 8px 8px 0;
    padding: .4rem .75rem;
    margin-bottom: .35rem;
    font-size: .82rem;
    color: #86efac;
    line-height: 1.4;
}
.flag-none {
    font-size: .82rem;
    color: #475569;
    font-style: italic;
}

/* ── Warning / info flags and keyword chips ── */
.flag-warn, .flag-info {
    display: block;
    border-left: 3px solid;
    border-radius: 0 8px 8px 0;
    padding: .4rem .75rem;
    margin-bottom: .35rem;
    font-size: .82rem;
    line-height: 1.4;
}
.flag-warn { background: #1c1208; border-color: #fbbf24; color: #fde68a; }
.flag-info { background: #0f1e2e; border-color: #38bdf8; color: #bae6fd; }
.kw-chip, .kw-chip-red, .kw-chip-amber {
    display: inline-block;
    border-radius: 99px;
    padding: .15rem .6rem;
    margin: 0 .3rem .3rem 0;
    font-size: .76rem;
}
.kw-chip       { background: #1e3a5f; color: #bae6fd; }
.kw-chip-red   { background: #7f1d1d; color: #fca5a5; }
.kw-chip-amber { background: #78350f; color: #fde68a; }

/* ── Section heading ── */
.sec-head {
    font-size: .72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .08em;
    color: #64748b;
    border-bottom: 1px solid #334155;
    padding-bottom: .3rem;
    margin: 1rem 0 .6rem 0;
}

/* ── Info note ── */
.info-note {
    background: #1e3a5f;
    border: 1px solid #1d4ed8;
    border-radius: 8px;
    padding: .5rem .85rem;
    font-size: .8rem;
    color: #93c5fd;
    margin-top: .5rem;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] { background: #0f172a !important; }

/* ── Sidebar info rows ── */
.sb-row {
    display: flex;
    justify-content: space-between;
    padding: .38rem 0;
    border-bottom: 1px solid #1e293b;
    font-size: .82rem;
}
.sb-row:last-child { border-bottom: none; }
.sb-key   { color: #64748b; }
.sb-value { color: #e2e8f0; font-weight: 600; }

/* ── Tabs ── */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: transparent;
    gap: 2px;
    border-bottom: 2px solid #1e293b;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    background: transparent;
    border: none;
    border-radius: 8px 8px 0 0;
    padding: .5rem 1rem;
    font-size: .85rem;
    font-weight: 600;
    color: #64748b;
}
[data-testid="stTabs"] [aria-selected="true"] {
    background: #1e293b !important;
    color: #38bdf8 !important;
    border-bottom: 2px solid #38bdf8 !important;
}

/* ── Inputs ── */
[data-testid="stTextInput"] input {
    background: #1e293b !important;
    border: 1.5px solid #334155 !important;
    border-radius: 10px !important;
    color: #f1f5f9 !important;
    font-size: .9rem !important;
}
[data-testid="stTextInput"] input:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 3px rgba(56,189,248,.15) !important;
}

/* ── Expanders ── */
[data-testid="stExpander"] {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
}

/* ── Metrics ── */
[data-testid="metric-container"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: .8rem 1rem;
}

/* ── Download button ── */
[data-testid="stDownloadButton"] button {
    background: #1e40af !important;
    color: #fff !important;
    border-radius: 8px !important;
    border: none !important;
    font-weight: 600 !important;
}

/* ── Top padding ── */
.block-container { padding-top: 1.2rem !important; }

/* ── Global spacing: every card gets breathing room ── */
.card { margin-bottom: 1rem !important; }

/* ── Columns gap so cards never touch each other ── */
div[data-testid="stHorizontalBlock"] {
    gap: 0.75rem !important;
}

/* ── Metric containers ── */
div[data-testid="metric-container"] {
    margin-bottom: .5rem !important;
}

/* ── Expanders ── */
div[data-testid="stExpander"] {
    margin-bottom: .6rem !important;
}

/* ── Nav buttons: more horizontal padding ── */
div[data-testid="stButton"] > button {
    padding: .45rem 1rem !important;
}

/* ── Section dividers ── */
hr {
    margin: 1.4rem 0 !important;
    border-color: #1e293b !important;
}

/* ── Dataframe tables ── */
div[data-testid="stDataFrame"] {
    margin-bottom: .8rem !important;
}

/* ── Charts ── */
div[data-testid="stArrowVegaLiteChart"],
div[data-testid="stVegaLiteChart"] {
    margin-bottom: .8rem !important;
}

/* ── Info notes ── */
.info-note {
    margin-top: .6rem !important;
    margin-bottom: .4rem !important;
}
</style>
""", unsafe_allow_html=True)

# ── Imports ────────────────────────────────────────────────────────────────────
from healthphish.explain import RiskExplainer          # noqa: E402
from healthphish.whatif import SCENARIOS, whatif_features, whatif_scenarios  # noqa: E402

# ── Sample URLs ───────────────────────────────────────────────────────────────
SAMPLES = {
    "Official: Apollo Hospitals":        "https://www.apollohospitals.com/doctors/cardiology",
    "Official: Ayushman Bharat portal":  "https://pmjay.gov.in/beneficiary/search",
    "Unknown clinic (legit-looking)":    "https://www.sunrisehospital.in/book-appointment",
    "Typosquat: look-alike character":   "http://apoll0hospitals.com/login",
    "Typosquat: missing letter":         "http://medantta.org/book-appointment",
    "Subdomain abuse":                   "http://fortishealthcare.com.verify-login.top/otp",
    "Same brand, wrong TLD":             "https://www.practo.xyz/claim",
    "Scam service domain":               "https://free-health-checkup-ayushman-card-apply.top/update-kyc",
    "'@' obfuscation":                   "http://www.hdfcergo.com@secure-update-center.xyz/login",
    "IP address host":                   "http://103.45.12.88:8080/starhealth/refund",
}

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def load_explainer() -> RiskExplainer | None:
    path = ROOT / "models" / "healthphish_model.joblib"
    return RiskExplainer(path) if path.exists() else None

ex = load_explainer()

# ── Helpers ────────────────────────────────────────────────────────────────────
def _cls(level: str) -> str:
    return {"Low": "low", "Medium": "medium", "High": "high"}[level]

def score_card_html(prob: float, level: str, domain: str, verdict: str) -> str:
    pct = min(max(prob * 100, 0), 100)
    c   = _cls(level)
    return f"""
    <div class="card">
      <div class="card-label">Phishing Risk Score</div>
      <div class="score-{c}">{pct:.1f}%</div>
      <div class="gauge-bg"><div class="gauge-{c}" style="width:{pct}%"></div></div>
      <span class="pill pill-{c}">{level} Risk</span>
      <div style="margin-top:.6rem;font-size:.88rem;color:#cbd5e1;">{verdict}</div>
      <div style="margin-top:.5rem;"><span class="domain-badge">{domain}</span></div>
    </div>"""

def flags_html(flags: list[dict], kind: str) -> str:
    if not flags:
        return '<span class="flag-none">None detected</span>'
    cls = "flag-red" if kind == "red" else "flag-green"
    return "".join(f'<span class="{cls}">{f["text"]}</span>' for f in flags)

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🩺 HealthPhish X</h1>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🩺 HealthPhish X")
    st.markdown("---")
    if ex:
        st.markdown(f"""
        <div class="sb-row"><span class="sb-key">Model</span><span class="sb-value">{ex.model_name}</span></div>
        <div class="sb-row"><span class="sb-key">Low threshold</span><span class="sb-value">&lt; {ex.low:.0%}</span></div>
        <div class="sb-row"><span class="sb-key">High threshold</span><span class="sb-value">≥ {ex.high:.0%}</span></div>
        <div class="sb-row"><span class="sb-key">Features</span><span class="sb-value">46 (offline)</span></div>
        <div class="sb-row"><span class="sb-key">Calibrated</span><span class="sb-value">Yes (sigmoid)</span></div>
        """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("""
    <div style="font-size:.78rem;color:#64748b;line-height:1.7;">
    ⚡ Fully offline — URLs scored from text only, never fetched.<br><br>
    ⚠️ Research prototype on synthetic data. Use as decision support, not a guarantee.
    </div>
    """, unsafe_allow_html=True)

# ── Guard ──────────────────────────────────────────────────────────────────────
if ex is None:
    st.error("No trained model found. Run `python -m healthphish.train` first.")
    st.stop()

# ── Custom navigation ─────────────────────────────────────────────────────────
# Info descriptions shown in each section's ℹ popover
_NAV_INFO = {
    "analyze":   ("🔍 Analyze URL",
                  "Paste or select a healthcare-related URL to get an instant ML-based "
                  "phishing risk score (0–100%). The calibrated Random Forest examines "
                  "46 lexical features — domain structure, brand similarity, healthcare "
                  "keywords and urgency phrases — without ever opening the link. You get "
                  "a risk gauge, plain-language red/green flags, a grouped evidence chart "
                  "showing which feature family drives the score, and a full feature table."),
    "whatif":    ("🧪 What-if",
                  "Study how the risk score changes when you edit the URL. Choose from "
                  "11 URL-level scenarios (switch to HTTPS, drop subdomains, correct the "
                  "domain to the nearest official brand, change the TLD, etc.) and see "
                  "the resulting score in a colour-coded table and bar chart. Feature-level "
                  "sliders let you flip individual signals (HTTPS, abused TLD, subdomain "
                  "depth, urgency keywords) to understand which ones matter most. Results "
                  "are model sensitivity — not a safety guarantee."),
    "batch":     ("📄 Batch Scan",
                  "Score hundreds of URLs at once. Paste one URL per line or upload a CSV "
                  "with a 'url' column (up to 2,000 URLs). Results are sorted by risk, "
                  "colour-coded High / Medium / Low, and downloadable as a CSV. Useful for "
                  "screening link lists from threat-intelligence feeds or auditing a "
                  "collection of suspected phishing URLs quickly."),
    "results":   ("📊 Model Results",
                  "The honest performance report for the trained model. Includes: held-out "
                  "test metrics (accuracy, precision, recall, F1, ROC-AUC), "
                  "Leave-One-Technique-Out (LOTO) generalisation results that show how well "
                  "the model handles unseen attack patterns, a feature-group ablation study "
                  "proving that healthcare-specific features add real value, and all 11 EDA "
                  "& evaluation figures. Read the LOTO results — not the random-split scores "
                  "— for an honest view of real-world performance."),
    "security":  ("🔐 Advanced Security",
                  "11 rule-based structural checks that are independent of the ML model. "
                  "Each check targets a specific obfuscation technique: Unicode/homoglyph "
                  "characters, punycode/IDN encoding, excessive percent-encoding, misleading "
                  "subdomains, deeply nested subdomain chains, IP-address hosts, suspicious "
                  "or invalid ports, special-character abuse (@, double-slash, many hyphens), "
                  "healthcare brand names in paths/queries, suspicious file extensions "
                  "(.exe/.php/.zip), and URL structure anomalies (very long URLs, deep paths, "
                  "path traversal). Compare the rule-based findings with the ML prediction "
                  "using the optional 'Also run ML' toggle."),
    "message":   ("💬 Message Analyzer",
                  "Analyse pasted SMS or WhatsApp messages for phishing signals — without "
                  "any live integration. The engine extracts embedded URLs and scores them "
                  "with the existing ML model, detects healthcare keywords, urgency and "
                  "sensitive phrases, 28 fake-payment patterns (pay now, policy lapsed, "
                  "UPI link…), 30 account-verification patterns (verify your Aadhaar, KYC "
                  "update, download report…), identifies which healthcare brands are "
                  "impersonated, and analyses the sender ID for brand-spoofing. The overall "
                  "risk score combines URL risk (50%), text signals (35%) and sender "
                  "suspicion (15%)."),
}

# Session-state key for the active tab
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "analyze"

# ── Nav CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Nav bar container ── */
.nav-bar {
    display: flex;
    align-items: center;
    gap: 0;
    background: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 14px;
    padding: .35rem .5rem;
    margin-bottom: 1.4rem;
}
.nav-left   { display:flex; gap:.3rem; flex:1; }
.nav-center { display:flex; justify-content:center; flex:0 0 auto; padding: 0 .8rem; }
.nav-right  { display:flex; justify-content:flex-end; flex:1; }

/* ── Each nav button cell (Streamlit column holding button + popover) ── */
div[data-testid="stHorizontalBlock"] { gap: 0 !important; }

/* ── Nav button base style ── */
div[data-testid="stButton"] > button {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    color: #64748b !important;
    font-size: .8rem !important;
    font-weight: 600 !important;
    padding: .4rem .7rem !important;
    transition: all .18s ease !important;
    white-space: nowrap !important;
    cursor: pointer !important;
    width: 100% !important;
}
div[data-testid="stButton"] > button:hover {
    background: #1e293b !important;
    color: #e2e8f0 !important;
    border-color: #334155 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(0,0,0,.35) !important;
}

/* ── Active tab button ── */
div[data-testid="stButton"] > button.nav-active,
div[data-testid="stButton"] > button[kind="primary"] {
    background: #1e3a5f !important;
    color: #38bdf8 !important;
    border-color: #1d4ed8 !important;
    box-shadow: 0 2px 8px rgba(37,99,235,.3) !important;
}

/* ── Divider pill between groups ── */
.nav-divider {
    width: 1px; background:#334155; height:28px;
    margin: auto .4rem; flex-shrink:0;
}

/* ── Info popover button — tiny icon, same row ── */
div[data-testid="stPopover"] button {
    background: transparent !important;
    border: none !important;
    color: #475569 !important;
    font-size: .72rem !important;
    padding: .1rem .3rem !important;
    min-height: unset !important;
    height: auto !important;
    width: auto !important;
}
div[data-testid="stPopover"] button:hover {
    color: #38bdf8 !important;
    background: transparent !important;
    transform: none !important;
    box-shadow: none !important;
}
</style>
""", unsafe_allow_html=True)

# ── Nav bar render ──────────────────────────────────────────────────────────────
def _nav_btn(key: str, label: str, cols):
    """Render a nav button + info popover in the given column pair."""
    btn_col, info_col = cols
    active = st.session_state["active_tab"] == key
    with btn_col:
        # Use type="primary" as a CSS hook for the active state
        if st.button(label, key=f"nav_{key}", type="primary" if active else "secondary",
                     use_container_width=True):
            st.session_state["active_tab"] = key
            st.rerun()
    with info_col:
        title, desc = _NAV_INFO[key]
        with st.popover("ℹ", use_container_width=False):
            st.markdown(f"**{title}**")
            st.markdown(desc)

# Left group: 4 tabs (analyze, whatif, batch, results)
# Center: advanced security
# Right: message analyzer
# Layout: [btn, info, btn, info, btn, info, btn, info] | divider | [btn, info] | divider | [btn, info]
_left  = st.columns([3,.6, 2.6,.6, 2.8,.6, 3.2,.6,  .3,  4.2,.6,  .3,  4.2,.6], gap="small")
# indices:           0  1  2  3  4  5  6  7    8    9 10   11   12 13

_nav_btn("analyze", "🔍 Analyze URL",      (_left[0],  _left[1]))
_nav_btn("whatif",  "🧪 What-if",          (_left[2],  _left[3]))
_nav_btn("batch",   "📄 Batch Scan",       (_left[4],  _left[5]))
_nav_btn("results", "📊 Model Results",    (_left[6],  _left[7]))
# divider
with _left[8]:
    st.markdown('<div class="nav-divider"></div>', unsafe_allow_html=True)
_nav_btn("security","🔐 Advanced Security",(_left[9],  _left[10]))
# divider
with _left[11]:
    st.markdown('<div class="nav-divider"></div>', unsafe_allow_html=True)
_nav_btn("message", "💬 Message Analyzer", (_left[12], _left[13]))

_active = st.session_state["active_tab"]

# ── Compatibility shims so existing tab code works unchanged ───────────────────
# Each section is guarded by `if _active == "<key>":` replacing `with tab_X:`


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Analyze URL
# ══════════════════════════════════════════════════════════════════════════════
if _active == "analyze":
    col_url, col_sample = st.columns([3, 2], gap="medium")
    with col_sample:
        sample = st.selectbox("Try an example", ["(custom URL)"] + list(SAMPLES), key="sample_sel")
    with col_url:
        default_url = SAMPLES.get(sample, st.session_state.get("url", ""))
        url = st.text_input(
            "Enter a healthcare-related URL",
            value=default_url,
            placeholder="https://www.example-hospital.in/book-appointment",
        )

    if url:
        st.session_state["url"] = url
        with st.spinner("Analysing…"):
            a = ex.assess(url)

        level = a["risk_level"]

        # ── Row 1: three columns ──
        c1, c2, c3 = st.columns([2, 3, 3], gap="medium")

        with c1:
            st.markdown(
                score_card_html(a["probability"], level, a["registered_domain"], a["verdict"]),
                unsafe_allow_html=True,
            )
            for n in a["notes"]:
                st.markdown(f'<div class="info-note">ℹ️ {n}</div>', unsafe_allow_html=True)

        with c2:
            st.markdown("""
            <div class="card">
              <div class="card-label">Evidence Families</div>
              <div style="font-size:.8rem;color:#64748b;margin-bottom:.4rem;">
                How much the risk drops when each group looks "typically legitimate" (occlusion)
              </div>
            </div>""", unsafe_allow_html=True)
            g = pd.Series(a["group_impact"]).rename("Impact on risk")
            st.bar_chart(g, height=160, width="stretch")

        with c3:
            st.markdown(f"""
            <div class="card">
              <div class="sec-head" style="margin-top:0">🚩 Red Flags</div>
              {flags_html(a['red_flags'], 'red')}
              <div class="sec-head">✅ Reassuring Signals</div>
              {flags_html(a['green_flags'], 'green')}
            </div>""", unsafe_allow_html=True)

        # ── Row 2: expanders ──
        e1, e2 = st.columns(2, gap="medium")
        with e1:
            with st.expander("🔬 Top model-attributed factors"):
                rows = (
                    [{"Direction": "↑ raises risk", "Factor": r["text"], "Impact": f"{r['impact']*100:+.1f} pts"}
                     for r in a["risk_factors"]]
                    + [{"Direction": "↓ lowers risk", "Factor": r["text"], "Impact": f"{r['impact']*100:+.1f} pts"}
                       for r in a["protective_factors"]]
                )
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                else:
                    st.caption("No single feature moves the score by > 1%.")
                st.caption("Correlated features share credit — use the group bars above alongside this.")

        with e2:
            with st.expander("🗂 All 46 extracted features"):
                feats = pd.Series(a["features"], name="Value").reset_index()
                feats.columns = ["Feature", "Value"]
                st.dataframe(feats, hide_index=True, width="stretch", height=300)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — What-if
# ══════════════════════════════════════════════════════════════════════════════
if _active == "whatif":
    st.markdown("""<div class="card"><span style="color:#94a3b8;font-size:.9rem;">
    Study how the risk score changes when you edit the URL or individual features.
    Results are <strong style="color:#e2e8f0;">model sensitivity</strong> — not a safety guarantee.
    </span></div>""", unsafe_allow_html=True)

    wurl = st.text_input(
        "URL to analyse",
        value=st.session_state.get("url", SAMPLES["Typosquat: look-alike character"]),
        key="w_url",
    )
    chosen = st.multiselect(
        "URL-level edits to test",
        list(SCENARIOS),
        default=list(SCENARIOS),
        format_func=lambda k: SCENARIOS[k][0],
    )

    if wurl:
        with st.spinner("Running scenarios…"):
            df_wi = whatif_scenarios(ex, wurl, chosen)

        if len(df_wi) > 1:
            show = df_wi.assign(
                risk_pct   = (df_wi["risk"] * 100).round(1),
                change_pts = (df_wi["delta"] * 100).round(1),
            )[["scenario", "url", "risk_pct", "change_pts", "level"]]
            show.columns = ["Scenario", "Resulting URL", "Risk %", "Δ pts", "Level"]

            def _color_row(row):
                bg = {"Low": "#052e16", "Medium": "#1c1208", "High": "#1c0a0a"}.get(row["Level"], "")
                return [f"background-color:{bg}" if bg else ""] * len(row)

            st.dataframe(
                show.style.apply(_color_row, axis=1),
                hide_index=True,
                width="stretch",
                height=min(40 + len(show) * 38, 420),
            )
            st.bar_chart(df_wi.set_index("scenario")["risk"], height=200, width="stretch")
        else:
            st.info("None of the selected edits apply to this URL.")

        st.markdown("---")
        st.markdown("**Feature-level overrides**")
        st.caption("Features treated independently — use for sensitivity only.")

        base = ex.vector(wurl).iloc[0]
        fc1, fc2, fc3, fc4 = st.columns(4)
        ov = {}
        ov["has_https"]          = int(fc1.checkbox("Uses HTTPS",         value=bool(base["has_https"])))
        ov["suspicious_tld"]     = int(fc2.checkbox("Abused TLD",         value=bool(base["suspicious_tld"])))
        ov["is_official_domain"] = int(fc3.checkbox("Is official domain", value=bool(base["is_official_domain"])))
        ov["has_at_symbol"]      = int(fc4.checkbox("Has @ symbol",       value=bool(base["has_at_symbol"])))

        fc5, fc6, fc7, fc8 = st.columns(4)
        ov["num_subdomains"] = fc5.slider("Subdomain levels",         0, 6,  int(base["num_subdomains"]))
        ov["urgency_kw"]     = fc6.slider("Urgency keywords",         0, 5,  int(base["urgency_kw"]))
        ov["sensitive_kw"]   = fc7.slider("Sensitive keywords",       0, 5,  int(base["sensitive_kw"]))
        ov["brand_min_edit"] = fc8.slider("Edits from nearest brand", 0, 15, int(base["brand_min_edit"]))

        changed = {k: v for k, v in ov.items() if float(v) != float(base.get(k, v))}
        if changed:
            r = whatif_features(ex, wurl, changed)
            m1, m2, m3 = st.columns(3)
            m1.metric("Original risk", f"{r['base_risk']:.1%}")
            m2.metric("What-if risk",  f"{r['new_risk']:.1%}",
                      f"{r['delta']*100:+.1f} pts", delta_color="inverse")
            m3.metric("Risk level",    r["level"])
        else:
            st.caption("Adjust a control above to see the effect.")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Batch Scan
# ══════════════════════════════════════════════════════════════════════════════
if _active == "batch":
    bc1, bc2 = st.columns([3, 2], gap="large")
    with bc1:
        txt = st.text_area(
            "Paste URLs — one per line",
            height=180,
            placeholder="https://www.example-hospital.in\nhttp://suspicious-site.top/login",
        )
    with bc2:
        st.markdown("<div style='height:1.4rem'></div>", unsafe_allow_html=True)
        up = st.file_uploader("…or upload CSV with a `url` column", type="csv")
        st.caption("Max 2,000 URLs per batch.")

    urls: list[str] = [u.strip() for u in txt.splitlines() if u.strip()]
    if up is not None:
        d = pd.read_csv(up)
        if "url" in d.columns:
            urls += d["url"].dropna().astype(str).tolist()
        else:
            st.error("CSV needs a column named `url`.")

    if urls:
        urls = urls[:2000]
        with st.spinner(f"Scoring {len(urls)} URLs…"):
            if len(urls) <= 200:
                res = pd.DataFrame([
                    {"URL": u, "Risk %": ex.assess(u, top_k=0)["risk_score"]}
                    for u in urls
                ])
            else:
                X = pd.concat([ex.vector(u) for u in urls], ignore_index=True)
                res = pd.DataFrame({"URL": urls, "Risk %": (ex.proba(X) * 100).round(1)})
            res["Level"] = res["Risk %"].map(lambda r: ex.level(r / 100))

        res = res.sort_values("Risk %", ascending=False).reset_index(drop=True)

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Total scanned",  len(res))
        s2.metric("🔴 High risk",   int((res["Level"] == "High").sum()))
        s3.metric("🟡 Medium risk", int((res["Level"] == "Medium").sum()))
        s4.metric("🟢 Low risk",    int((res["Level"] == "Low").sum()))

        def _hl(row):
            bg = {"High": "#1c0a0a", "Medium": "#1c1208", "Low": "#052e16"}.get(row["Level"], "")
            return [f"background-color:{bg}"] * len(row)

        st.dataframe(
            res.style.apply(_hl, axis=1),
            hide_index=True,
            width="stretch",
            height=min(60 + len(res) * 38, 520),
        )
        st.download_button(
            "⬇️  Download results CSV",
            res.to_csv(index=False),
            "healthphish_results.csv",
            "text/csv",
        )

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Model Results
# ══════════════════════════════════════════════════════════════════════════════
if _active == "results":
    mc_path = ROOT / "reports" / "model_comparison.csv"
    if not mc_path.exists():
        st.info("Run `python -m healthphish.train` to generate results.")
    else:
        # Performance table
        st.markdown("#### Held-out Test Performance")
        st.caption("Near-saturated because dataset is partly synthetic — LOTO below is the honest test.")
        mc = pd.read_csv(mc_path)
        mc_disp = mc[["model","cv_f1_mean","accuracy","precision","recall","f1","roc_auc","fpr"]].copy()
        mc_disp.columns = ["Model","CV F1","Accuracy","Precision","Recall","F1","ROC-AUC","FPR"]

        def _best(s):
            return ["background-color:#1e3a5f;color:#93c5fd;font-weight:700" if v == s.max() else "" for v in s == s.max()]

        st.dataframe(
            mc_disp.style
                   .apply(_best, subset=["CV F1","F1","ROC-AUC"])
                   .format({"CV F1":"{:.4f}","Accuracy":"{:.4f}","Precision":"{:.4f}",
                             "Recall":"{:.4f}","F1":"{:.4f}","ROC-AUC":"{:.4f}","FPR":"{:.4f}"}),
            hide_index=True, width="stretch",
        )

        # LOTO
        lo_path = ROOT / "reports" / "loto_generalisation.csv"
        if lo_path.exists():
            st.markdown("---")
            st.markdown("#### Generalisation: Leave-One-Technique-Out (LOTO)")
            st.caption("Train without one attack technique, test on unseen technique. More honest than random split.")
            lo = pd.read_csv(lo_path)
            piv = lo.pivot(index="technique", columns="model", values="recall_unseen").round(2)

            def _heat(val):
                try:
                    v = float(val)
                    r = int(180 * (1 - v))
                    g = int(180 * v)
                    return f"background-color:rgb({r+20},{g+20},40);color:#f1f5f9;font-weight:600;"
                except Exception:
                    return ""

            st.dataframe(piv.style.map(_heat), width="stretch")

        # Ablation
        ab_path = ROOT / "reports" / "ablation_feature_groups.csv"
        if ab_path.exists():
            st.markdown("---")
            st.markdown("#### Ablation — Do Healthcare-Specific Features Help?")
            ab = pd.read_csv(ab_path)
            rf = ab[ab["model"] == "Random Forest"][
                ["features","n_features","test_f1","loto_mean_recall"]
            ].copy()
            rf.columns = ["Feature Set","# Features","Test F1","LOTO Mean Recall"]
            st.dataframe(
                rf.style.format({"Test F1":"{:.3f}","LOTO Mean Recall":"{:.3f}"}),
                hide_index=True, width="stretch",
            )

        # Figures — 2 per row
        figs = sorted((ROOT / "reports" / "figures").glob("*.png"))
        if figs:
            st.markdown("---")
            st.markdown("#### EDA & Evaluation Figures")
            for i in range(0, len(figs), 2):
                fc1, fc2 = st.columns(2, gap="medium")
                fc1.image(str(figs[i]),   caption=figs[i].stem.replace("_"," "),   width="stretch")
                if i + 1 < len(figs):
                    fc2.image(str(figs[i+1]), caption=figs[i+1].stem.replace("_"," "), width="stretch")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Advanced URL Security Checks
# ══════════════════════════════════════════════════════════════════════════════
if _active == "security":
    from healthphish.url_security import run_security_checks, HIGH, MEDIUM, LOW, INFO, SEVERITY_ORDER

    st.markdown("""
    <div class="card">
      <span style="color:#94a3b8;font-size:.9rem;">
        Performs <strong style="color:#e2e8f0;">11 structural and obfuscation-focused checks</strong>
        on a URL — Unicode homoglyphs, punycode, encoding, misleading subdomains, nested domains,
        IP hosts, suspicious ports, special characters, brand placement, file extensions and
        structure anomalies. Completely offline. Results are independent of the ML model
        but you can also run the ML prediction and compare the two views.
      </span>
    </div>""", unsafe_allow_html=True)

    # ── Input ─────────────────────────────────────────────────────────────────
    # Security-specific sample URLs — cover every check category so users can
    # explore each type of structural anomaly without typing a URL manually.
    SEC_SAMPLES = {
        "(custom URL)":                        "",
        # ── Legitimate ──────────────────────────────────────────────────────
        "✅ Official: Apollo Hospitals":        "https://www.apollohospitals.com/doctors/cardiology",
        "✅ Official: Ayushman Bharat portal":  "https://pmjay.gov.in/beneficiary/search",
        "✅ Unknown clinic (legit-looking)":    "https://www.sunrisehospital.in/book-appointment",
        # ── Homoglyph / Unicode ─────────────────────────────────────────────
        "🔡 Typosquat: look-alike character":  "http://apoll0hospitals.com/login",
        "🔡 Typosquat: missing letter":        "http://medantta.org/book-appointment",
        "🌐 Mixed-script Cyrillic lookalike":  "https://аpollohospitals.com/",
        "🌐 Punycode / IDN domain":            "https://xn--apollhospitals-x5b.com/",
        # ── Obfuscation techniques ───────────────────────────────────────────
        "🔗 Subdomain abuse":                  "http://fortishealthcare.com.verify-login.top/otp",
        "🔗 '@' obfuscation":                  "http://www.hdfcergo.com@secure-update-center.xyz/login",
        "🔗 Encoded null byte in path":        "http://evil.top/report%00.pdf?ref=apollo",
        "🔗 Double-encoded characters":        "https://evil.xyz/%252Flogin?user=admin",
        # ── IP / Port anomalies ──────────────────────────────────────────────
        "🖥️ IP address host":                  "http://103.45.12.88:8080/starhealth/refund",
        "🔌 Non-standard port":                "http://apollo-helpdesk.xyz:8080/kyc-update",
        "🔌 Out-of-range port":                "https://phishing.xyz:99999/login",
        # ── Brand in path / extensions ───────────────────────────────────────
        "📁 Official domain in path":          "http://evil.top/apollohospitals.com/verify",
        "📁 Suspicious .exe extension":        "http://evil.top/apollo-report-download.exe",
        "📁 Suspicious .php extension":        "http://free-health.top/update.php?id=12345",
        # ── Structure anomalies ──────────────────────────────────────────────
        "📏 Extremely long URL":               "http://evil.top/free-health-checkup-" + "a" * 200,
        "🔀 Scam service domain":              "https://free-health-checkup-ayushman-card-apply.top/update-kyc",
        "🔀 Same brand, wrong TLD":            "https://www.practo.xyz/claim",
    }

    # Selectbox must be rendered BEFORE the text input so its value is
    # available when computing the default — same pattern as Analyze URL tab.
    _sc1, _sc2, _sc3 = st.columns([3, 2, 1], gap="medium")
    with _sc2:
        sec_sample = st.selectbox(
            "Try an example",
            list(SEC_SAMPLES.keys()),
            index=0,
            key="sec_sample_sel",
        )
    with _sc3:
        st.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)
        also_run_ml = st.checkbox(
            "Also run ML",
            value=True,
            key="sec_ml_checkbox",
        )
    # When a real sample is selected, push the URL directly into the widget's
    # session-state key so Streamlit renders it immediately on this pass.
    _sample_url = SEC_SAMPLES.get(sec_sample, "")
    if _sample_url:
        st.session_state["sec_url_input"] = _sample_url
    elif sec_sample == "(custom URL)":
        # On "(custom URL)", restore whatever was last typed manually
        if "sec_url_typed" in st.session_state:
            st.session_state["sec_url_input"] = st.session_state["sec_url_typed"]
    with _sc1:
        sec_url = st.text_input(
            "URL to inspect",
            placeholder="https://www.example-hospital.in/book-appointment",
            key="sec_url_input",
        )
    # Persist custom-typed URL so it survives sample-selector round-trips
    if sec_sample == "(custom URL)" and sec_url:
        st.session_state["sec_url_typed"] = sec_url

    if sec_url and sec_url.strip():
        with st.spinner("Running security checks…"):
            sec_report = run_security_checks(sec_url)

        # ── Summary bar ───────────────────────────────────────────────────────
        st.markdown("---")
        sv_counts = sec_report.counts_by_severity
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        sc1.metric("Checks run",       sec_report.total_checks)
        sc2.metric("🚨 Issues found",  sec_report.n_detected)
        sc3.metric("🔴 High",          sv_counts[HIGH])
        sc4.metric("🟡 Medium",        sv_counts[MEDIUM])
        sc5.metric("🔵 Low / Info",    sv_counts[LOW] + sv_counts[INFO])

        # Structural assessment badge
        highest = sec_report.highest_severity
        badge_css = {HIGH: "flag-red", MEDIUM: "flag-warn", LOW: "flag-info", INFO: "flag-green"}
        st.markdown(
            f'<span class="{badge_css.get(highest, "flag-info")}">'
            f'<strong>Structural Assessment:</strong> {sec_report.structural_assessment}'
            f'</span>',
            unsafe_allow_html=True,
        )

        # ── Top findings ──────────────────────────────────────────────────────
        if sec_report.top_findings:
            st.markdown("---")
            st.markdown("#### 🔎 Key Findings")
            for c in sec_report.top_findings:
                sev_css = {HIGH: "flag-red", MEDIUM: "flag-warn", LOW: "flag-info", INFO: "flag-green"}
                sev_emoji = {HIGH: "🔴", MEDIUM: "🟡", LOW: "🔵", INFO: "ℹ️"}
                st.markdown(
                    f'<span class="{sev_css.get(c.severity, "flag-info")}">'
                    f'<strong>{sev_emoji.get(c.severity,"")} [{c.severity}] {c.check_name}</strong>'
                    f' — <em>{c.component}</em><br>'
                    f'{c.explanation}'
                    + (f'<br><code style="font-size:.78rem;opacity:.8;">Evidence: {c.evidence}</code>' if c.evidence else "")
                    + f'</span>',
                    unsafe_allow_html=True,
                )

        # ── Full check table ──────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### 📋 All Security Checks")

        import pandas as _pd
        rows_data = []
        for c in sorted(sec_report.checks,
                        key=lambda x: (-SEVERITY_ORDER[x.severity] * int(x.detected), x.check_name)):
            status_icon = {
                True:  {HIGH: "🔴 Detected", MEDIUM: "🟡 Detected", LOW: "🔵 Detected", INFO: "ℹ️ Info"},
                False: {},
            }
            status = status_icon[True].get(c.severity, "🟢 Detected") if c.detected else "✅ Clear"
            rows_data.append({
                "Check":         c.check_name,
                "Component":     c.component,
                "Status":        status,
                "Severity":      c.severity if c.detected else "—",
                "Finding":       c.explanation[:100] + ("…" if len(c.explanation) > 100 else ""),
                "Evidence":      c.evidence[:60] + ("…" if len(c.evidence) > 60 else "") if c.evidence else "—",
            })

        df_sec = _pd.DataFrame(rows_data)

        def _sec_row_color(row):
            if "🔴" in str(row["Status"]): bg = "#1c0a0a"
            elif "🟡" in str(row["Status"]): bg = "#1c1208"
            elif "🔵" in str(row["Status"]): bg = "#0f1e2e"
            elif "ℹ️" in str(row["Status"]): bg = "#0f1e2e"
            else: bg = "#052e16"
            return [f"background-color:{bg}"] * len(row)

        st.dataframe(
            df_sec.style.apply(_sec_row_color, axis=1),
            hide_index=True,
            width="stretch",
            height=min(44 + len(df_sec) * 38, 540),
        )

        # ── Per-check detail expanders ────────────────────────────────────────
        detected_checks = [c for c in sec_report.checks if c.detected]
        if detected_checks:
            st.markdown("---")
            st.markdown("#### 🔬 Detected Issue Details")
            sorted_checks = sorted(detected_checks,
                                   key=lambda c: SEVERITY_ORDER[c.severity], reverse=True)
            for c in sorted_checks:
                sev_emoji = {HIGH: "🔴", MEDIUM: "🟡", LOW: "🔵", INFO: "ℹ️"}
                with st.expander(
                    f"{sev_emoji.get(c.severity,'')}  [{c.severity}]  {c.check_name}  "
                    f"— {c.component}",
                    expanded=(c.severity == HIGH),
                ):
                    d1, d2 = st.columns([2, 1], gap="medium")
                    with d1:
                        st.markdown(f"**Explanation**")
                        st.markdown(c.explanation)
                    with d2:
                        st.markdown("**Details**")
                        st.markdown(f"- **Check:** {c.check_name}")
                        st.markdown(f"- **Component:** `{c.component}`")
                        st.markdown(f"- **Severity:** {c.severity}")
                        if c.evidence:
                            st.code(c.evidence, language=None)

        # ── Optional ML prediction ────────────────────────────────────────────
        if also_run_ml:
            st.markdown("---")
            st.markdown("#### 🤖 ML Prediction (Analyze URL model)")
            st.caption(
                "This is the existing calibrated Random Forest result. It uses 46 lexical "
                "features and is independent of the rule-based security checks above."
            )
            with st.spinner("Running ML prediction…"):
                ml_a = ex.assess(sec_url)

            ml_level  = ml_a["risk_level"]
            ml_c      = _cls(ml_level)
            ml_col1, ml_col2 = st.columns([1, 2], gap="medium")
            with ml_col1:
                st.markdown(
                    score_card_html(ml_a["probability"], ml_level,
                                    ml_a["registered_domain"], ml_a["verdict"]),
                    unsafe_allow_html=True,
                )
            with ml_col2:
                st.markdown(f"""
                <div class="card">
                  <div class="sec-head" style="margin-top:0;">🚩 ML Red Flags</div>
                  {flags_html(ml_a['red_flags'], 'red')}
                  <div class="sec-head">✅ ML Reassuring Signals</div>
                  {flags_html(ml_a['green_flags'], 'green')}
                </div>""", unsafe_allow_html=True)

        # ── Download ──────────────────────────────────────────────────────────
        import json as _json
        sec_dict = {
            "url": sec_url,
            "total_checks": sec_report.total_checks,
            "n_detected": sec_report.n_detected,
            "highest_severity": sec_report.highest_severity,
            "structural_assessment": sec_report.structural_assessment,
            "checks": [
                {
                    "check_id": c.check_id,
                    "check_name": c.check_name,
                    "component": c.component,
                    "detected": c.detected,
                    "severity": c.severity,
                    "explanation": c.explanation,
                    "evidence": c.evidence,
                }
                for c in sec_report.checks
            ],
        }
        st.download_button(
            "⬇️  Download security report (JSON)",
            data=_json.dumps(sec_dict, indent=2),
            file_name="healthphish_security_report.json",
            mime="application/json",
        )

    elif sec_url is not None and sec_url.strip() == "" and "sec_url_input" in st.session_state:
        st.info("Enter a URL above to begin the advanced security inspection.")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Message Analyzer (SMS / WhatsApp)
# ══════════════════════════════════════════════════════════════════════════════
if _active == "message":
    from healthphish.message_analyzer import (
        analyse_message, SMS, WHATSAPP,
    )

    st.markdown("""
    <div class="card">
      <span style="color:#94a3b8;font-size:.9rem;">
        Paste an <strong style="color:#e2e8f0;">SMS or WhatsApp message</strong> to analyse it
        for phishing signals — healthcare brand impersonation, urgency language,
        fake-payment and account-verification phrases, embedded URL scoring and
        suspicious sender IDs. Completely offline. Message text is never transmitted.
      </span>
    </div>""", unsafe_allow_html=True)

    # ── Sample messages ───────────────────────────────────────────────────────
    MSG_SAMPLES = {
        "(paste your own message)": ("", SMS, ""),
        # Fake appointment
        "📅 Fake appointment confirmation": (
            "Dear Patient, your appointment with Apollo Hospitals is confirmed for tomorrow "
            "10:00 AM. Confirm here: http://apoll0hospitals-appt.top/confirm?id=8821 "
            "or call 1800-XXX-XXXX. Ignore if already confirmed. -APOLLO",
            SMS,
            "APOLLO",
        ),
        # Medical report link
        "🔬 Fake medical-report download": (
            "Your lab report from Dr Lal PathLabs is ready. Download now: "
            "http://lalpathlb-reports.top/download?token=abc123&otp=verify "
            "Report expires in 24 hrs. Enter OTP to access. Do NOT share OTP. -LALPATH",
            SMS,
            "LALPATH",
        ),
        # Pharmacy offer
        "💊 Fake pharmacy offer": (
            "OFFER ALERT! Get 40% OFF on all medicines at NetMeds! Limited time. "
            "Claim now: https://netmeds-offer.xyz/claim?ref=whatsapp "
            "Use code HEALTH40. Valid for 2 hrs only. Free delivery above ₹299. "
            "Forward to 5 friends to unlock ₹200 cashback! -NETMDS",
            WHATSAPP,
            "+91 98765 43210",
        ),
        # Insurance renewal
        "🛡️ Fake insurance renewal": (
            "Your Star Health Insurance policy is expiring in 3 days! "
            "Renew now to avoid lapse. Click: http://starhealth-renew.icu/policy "
            "Pay premium online. Your Aadhaar & PAN required for KYC update. "
            "Policy No: SH/2026/XXXXX. Call 1800-XXX-XXXX -STARHL",
            SMS,
            "STARHL",
        ),
        # Government scheme impersonation
        "🏛️ Govt scheme impersonation (PM-JAY)": (
            "आपका Ayushman Bharat card PMJAY apply हो गया है! "
            "Free treatment up to ₹5 lakh. Download card: "
            "https://pmjay-card-apply.top/download-card?uid=XXXX "
            "Enter Aadhaar no. & OTP to activate. Limited slots. Apply now! -PMJAY",
            WHATSAPP,
            "PMJAY",
        ),
        # Legitimate-looking (low risk)
        "✅ Legit: CoWIN vaccine reminder": (
            "Dear citizen, your COVID-19 booster dose is due. "
            "Book your slot at https://cowin.gov.in or visit your nearest centre. "
            "For queries call 1075. -CoWIN",
            SMS,
            "CoWIN",
        ),
        # Shortener with brand claim
        "🔗 Shortened URL with brand claim": (
            "Apollo Hospitals: Your consultation is confirmed. "
            "Join video call: https://bit.ly/ApolloConsult2026 "
            "Meeting ID: 8821-XXXX  Password: health -APOLLO",
            WHATSAPP,
            "APOLLO",
        ),
    }

    def _get_sample_sender(key: str) -> str:
        entry = MSG_SAMPLES.get(key, ("", SMS, ""))
        return entry[2] if len(entry) > 2 else ""

    # ── Input ─────────────────────────────────────────────────────────────────
    _ms1, _ms2 = st.columns([2, 3], gap="medium")
    with _ms2:
        msg_sample_key = st.selectbox(
            "Load a sample message",
            list(MSG_SAMPLES.keys()),
            index=0,
            key="msg_sample_sel",
        )

    _sample_text, _sample_source, _sample_sender = MSG_SAMPLES.get(msg_sample_key, ("", SMS, ""))

    # When a real sample is selected, push its text directly into the widget's
    # session-state key so Streamlit renders it immediately on this pass.
    if _sample_text:
        st.session_state["msg_text_area"]   = _sample_text
        st.session_state["msg_sender_input"] = _get_sample_sender(msg_sample_key)

    with _ms1:
        msg_source = st.radio(
            "Message source",
            [SMS, WHATSAPP],
            index=0 if _sample_source == SMS else 1,
            horizontal=True,
            key="msg_source_radio",
        )

    msg_text = st.text_area(
        "Paste message here",
        height=180,
        placeholder=(
            "Paste the full SMS or WhatsApp message text here…\n"
            "Example: Dear Patient, your report is ready. Download: http://…"
        ),
        key="msg_text_area",
    )
    if msg_sample_key == "(paste your own message)" and msg_text:
        st.session_state["msg_typed"] = msg_text

    # Optional sender info — pre-filled from sample, editable by user
    msg_sender = st.text_input(
        "Sender ID or phone number (optional)",
        placeholder="e.g. APOLLO, +91 98XXXX XXXX, or leave blank",
        key="msg_sender_input",
    )

    # ── Analyse ───────────────────────────────────────────────────────────────
    if msg_text and msg_text.strip():
        with st.spinner("Analysing message…"):
            try:
                msg_report = analyse_message(
                    text=msg_text,
                    source=msg_source,
                    sender_id=msg_sender,
                    explainer=ex,
                )
            except Exception as _exc:
                st.error(f"Analysis failed: {_exc}")
                st.stop()

        level   = msg_report.overall_level
        lv_cls  = _cls(level)

        # ── Section 1: Overall risk + indicators ──────────────────────────────
        st.markdown("---")
        st.markdown("### 📊 Overall Assessment")

        ov1, ov2 = st.columns([1, 2], gap="medium")
        with ov1:
            st.markdown(
                f"""<div class="card">
                  <div class="card-label">Message Risk Score</div>
                  <div class="score-{lv_cls}">{msg_report.overall_score:.1f}%</div>
                  <div class="gauge-bg">
                    <div class="gauge-{lv_cls}" style="width:{msg_report.overall_score}%"></div>
                  </div>
                  <span class="pill pill-{lv_cls}">{level} Risk</span>
                  <div style="margin-top:.7rem;font-size:.85rem;color:#cbd5e1;">
                    {msg_report.overall_verdict}
                  </div>
                  <div style="margin-top:.5rem;">
                    <span class="domain-badge">{msg_source}</span>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )

        with ov2:
            st.markdown('<div class="card"><div class="card-label">Key Indicators</div>',
                        unsafe_allow_html=True)
            for ind in msg_report.indicators:
                if ind.startswith("🚩"):
                    st.markdown(f'<span class="flag-red">{ind}</span>', unsafe_allow_html=True)
                elif ind.startswith("⚠️"):
                    st.markdown(f'<span class="flag-warn">{ind}</span>', unsafe_allow_html=True)
                elif ind.startswith("✅"):
                    st.markdown(f'<span class="flag-green">{ind}</span>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<span class="flag-info">{ind}</span>', unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Section 2: Sender analysis ────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 📱 Sender Analysis")
        si = msg_report.sender_info
        sa1, sa2 = st.columns(2, gap="medium")

        with sa1:
            si_pill = (
                '<span class="pill pill-high" style="font-size:.72rem;">🚩 Suspicious</span>'
                if si.get("suspicious") else
                '<span class="pill pill-low" style="font-size:.72rem;">✅ Not suspicious</span>'
            )
            st.markdown(f"""
            <div class="card">
              <div class="card-label">Sender ID</div>
              <div style="font-size:.9rem;color:#e2e8f0;margin-bottom:.5rem;">
                {si.get('raw') or '<i style="color:#475569;">not provided</i>'}
              </div>
              {si_pill}
              <div style="font-size:.8rem;color:#64748b;margin-top:.4rem;">
                Type: {si.get('type','none')}
              </div>
            </div>""", unsafe_allow_html=True)

        with sa2:
            if si.get("notes"):
                for note in si["notes"]:
                    st.markdown(f'<span class="flag-warn">{note}</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="flag-info">No sender-ID anomalies detected.</span>',
                            unsafe_allow_html=True)

        # ── Section 3: Content analysis ───────────────────────────────────────
        st.markdown("---")
        st.markdown("### 🔍 Message Content Analysis")

        ca1, ca2, ca3 = st.columns(3, gap="medium")

        def _chips_html(words, kind="info"):
            if not words: return '<span class="flag-none">None detected</span>'
            cls = {"red": "kw-chip-red", "amber": "kw-chip-amber"}.get(kind, "kw-chip")
            return "".join(f'<span class="{cls}">{w}</span>' for w in words)

        ca1.markdown(f"""
        <div class="card">
          <div class="card-label">🚨 Urgency / Lure ({len(msg_report.urgency_keywords)})</div>
          {_chips_html(msg_report.urgency_keywords, 'red')}
        </div>""", unsafe_allow_html=True)

        ca2.markdown(f"""
        <div class="card">
          <div class="card-label">🔐 Sensitive / Credential ({len(msg_report.sensitive_keywords)})</div>
          {_chips_html(msg_report.sensitive_keywords, 'amber')}
        </div>""", unsafe_allow_html=True)

        ca3.markdown(f"""
        <div class="card">
          <div class="card-label">🏥 Healthcare Keywords ({len(msg_report.health_keywords)})</div>
          {_chips_html(msg_report.health_keywords)}
        </div>""", unsafe_allow_html=True)

        # Fake-payment / account phrases
        ph1, ph2 = st.columns(2, gap="medium")
        ph1.markdown(f"""
        <div class="card">
          <div class="card-label">💳 Fake Payment Phrases ({len(msg_report.payment_phrases)})</div>
          {_chips_html(msg_report.payment_phrases, 'red')}
        </div>""", unsafe_allow_html=True)

        ph2.markdown(f"""
        <div class="card">
          <div class="card-label">🔑 Account-Verification Phrases ({len(msg_report.account_phrases)})</div>
          {_chips_html(msg_report.account_phrases, 'amber')}
        </div>""", unsafe_allow_html=True)

        # ── Section 4: Brand mentions ─────────────────────────────────────────
        st.markdown("---")
        st.markdown("### 🏷️ Healthcare Brand Mentions")
        if msg_report.brands_found:
            import pandas as _pd_msg
            brands_df = _pd_msg.DataFrame([
                {
                    "Brand":    b["name"],
                    "Category": b["category"].capitalize(),
                    "Token found": b["token"],
                    "Official URL in message": "✅" if any(
                        r.registered_domain == b["domain"]
                        for r in msg_report.url_results
                    ) else "❌ No",
                }
                for b in msg_report.brands_found
            ])

            def _brand_row_hl(row):
                return ["background-color:#1c0a0a" if "❌" in str(row["Official URL in message"])
                        else "background-color:#052e16"] * len(row)

            st.dataframe(
                brands_df.style.apply(_brand_row_hl, axis=1),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "🔴 Red rows = brand name appears in the message text but no link to "
                "the official domain was found — a common phishing signal."
            )
        else:
            st.info("No known healthcare brand names detected in the message text.")

        # ── Section 5: URL results ────────────────────────────────────────────
        st.markdown("---")
        st.markdown(f"### 🔗 Embedded URLs ({len(msg_report.url_results)})")

        if not msg_report.url_results:
            st.info("No URLs extracted from this message.")
        else:
            import pandas as _pd_url
            url_rows = []
            for r in msg_report.url_results:
                emoji = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(r.risk_level, "")
                url_rows.append({
                    "URL":     r.url,
                    "Domain":  r.registered_domain,
                    "Risk %":  r.risk_score,
                    "Level":   f"{emoji} {r.risk_level}",
                    "Verdict": r.verdict,
                })
            df_u = _pd_url.DataFrame(url_rows)

            def _url_hl(row):
                bg = {"🔴": "#1c0a0a", "🟡": "#1c1208", "🟢": "#052e16"}
                for k, v in bg.items():
                    if k in str(row["Level"]): return [f"background-color:{v}"] * len(row)
                return [""] * len(row)

            st.dataframe(
                df_u.style.apply(_url_hl, axis=1),
                hide_index=True,
                width="stretch",
                height=min(60 + len(df_u) * 38, 380),
            )

            # Per-URL detail
            for r in msg_report.url_results:
                c = _cls(r.risk_level)
                emoji = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(r.risk_level, "")
                with st.expander(
                    f"{emoji}  {r.url[:80]}{'…' if len(r.url)>80 else ''}  —  "
                    f"{r.risk_score:.1f}% {r.risk_level}",
                    expanded=(r.risk_level == "High"),
                ):
                    d1, d2 = st.columns([1, 2], gap="medium")
                    with d1:
                        st.markdown(f"""
                        <div class="card">
                          <div class="card-label">Risk Score</div>
                          <div class="score-{c}">{r.risk_score:.1f}%</div>
                          <div class="gauge-bg">
                            <div class="gauge-{c}" style="width:{r.risk_score}%"></div>
                          </div>
                          <span class="pill pill-{c}">{r.risk_level} Risk</span>
                          <div style="margin-top:.5rem;">
                            <span class="domain-badge">{r.registered_domain}</span>
                          </div>
                        </div>""", unsafe_allow_html=True)
                    with d2:
                        red_html   = "".join(
                            f'<span class="flag-red">{f["text"]}</span>'
                            for f in r.red_flags
                        ) or '<span class="flag-none">None detected</span>'
                        green_html = "".join(
                            f'<span class="flag-green">{f["text"]}</span>'
                            for f in r.green_flags
                        ) or '<span class="flag-none">None detected</span>'
                        st.markdown(f"""
                        <div class="card">
                          <div class="sec-head" style="margin-top:0;">🚩 Red Flags</div>
                          {red_html}
                          <div class="sec-head">✅ Reassuring Signals</div>
                          {green_html}
                        </div>""", unsafe_allow_html=True)

        # ── Download ──────────────────────────────────────────────────────────
        import json as _json_msg
        msg_dict = {
            "source":          msg_report.source,
            "sender_id":       msg_report.sender_id,
            "overall_score":   msg_report.overall_score,
            "overall_level":   msg_report.overall_level,
            "overall_verdict": msg_report.overall_verdict,
            "urgency_keywords":   msg_report.urgency_keywords,
            "sensitive_keywords": msg_report.sensitive_keywords,
            "payment_phrases":    msg_report.payment_phrases,
            "account_phrases":    msg_report.account_phrases,
            "brands_found":       [b["name"] for b in msg_report.brands_found],
            "urls": [
                {"url": r.url, "risk_score": r.risk_score, "risk_level": r.risk_level,
                 "domain": r.registered_domain}
                for r in msg_report.url_results
            ],
            "indicators": msg_report.indicators,
        }
        st.markdown("---")
        st.download_button(
            "⬇️  Download analysis report (JSON)",
            data=_json_msg.dumps(msg_dict, indent=2),
            file_name="healthphish_message_report.json",
            mime="application/json",
        )



