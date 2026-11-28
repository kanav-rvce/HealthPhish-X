"""HealthPhish X — Email Analyzer page.

Streamlit multi-page app page. Supports:
  - Pasting raw email text (with or without RFC headers)
  - Uploading a .eml file
  - Sender-domain analysis
  - Healthcare / urgency / sensitive keyword detection
  - Embedded URL extraction and per-URL scoring
  - Overall email phishing risk assessment
"""
from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(
    page_title="Email Analyzer — HealthPhish X",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS (same dark theme as main app) ─────────────────────────────────────────
st.markdown("""
<style>
#MainMenu { visibility: hidden; }
footer    { visibility: hidden; }
header    { visibility: hidden; }
.block-container { padding-top: 1.2rem !important; }

.hero {
    background: linear-gradient(135deg, #1e3a8a 0%, #0e7490 100%);
    border-radius: 14px;
    padding: 1.8rem 2.4rem 1.4rem 2.4rem;
    margin-bottom: 1.4rem;
    color: #ffffff;
}
.hero h1 { margin:0 0 .3rem 0; font-size:1.8rem; font-weight:700; }
.hero p  { margin:0; font-size:.88rem; opacity:.82; }

.card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-bottom: .8rem;
}
.card-label {
    font-size:.7rem; font-weight:700; text-transform:uppercase;
    letter-spacing:.09em; color:#94a3b8; margin-bottom:.45rem;
}
.score-low    { font-size:2.4rem; font-weight:800; color:#4ade80; line-height:1; }
.score-medium { font-size:2.4rem; font-weight:800; color:#fbbf24; line-height:1; }
.score-high   { font-size:2.4rem; font-weight:800; color:#f87171; line-height:1; }

.gauge-bg     { background:#334155; border-radius:99px; height:10px; margin:.5rem 0 .7rem 0; overflow:hidden; }
.gauge-low    { height:10px; border-radius:99px; background:linear-gradient(90deg,#166534,#4ade80); }
.gauge-medium { height:10px; border-radius:99px; background:linear-gradient(90deg,#92400e,#fbbf24); }
.gauge-high   { height:10px; border-radius:99px; background:linear-gradient(90deg,#991b1b,#f87171); }

.pill        { display:inline-block; padding:.28rem .85rem; border-radius:99px; font-size:.78rem; font-weight:700; }
.pill-low    { background:#14532d; color:#86efac; }
.pill-medium { background:#78350f; color:#fde68a; }
.pill-high   { background:#7f1d1d; color:#fca5a5; }

.domain-badge {
    display:inline-block; background:#0f172a; color:#7dd3fc;
    border:1px solid #1e40af; border-radius:6px;
    padding:.18rem .55rem; font-size:.76rem; font-family:monospace; font-weight:600;
}
.flag-red {
    display:block; background:#1c0a0a; border-left:3px solid #f87171;
    border-radius:0 8px 8px 0; padding:.4rem .75rem; margin-bottom:.3rem;
    font-size:.82rem; color:#fca5a5; line-height:1.4;
}
.flag-green {
    display:block; background:#052e16; border-left:3px solid #4ade80;
    border-radius:0 8px 8px 0; padding:.4rem .75rem; margin-bottom:.3rem;
    font-size:.82rem; color:#86efac; line-height:1.4;
}
.flag-warn {
    display:block; background:#1c1208; border-left:3px solid #fbbf24;
    border-radius:0 8px 8px 0; padding:.4rem .75rem; margin-bottom:.3rem;
    font-size:.82rem; color:#fde68a; line-height:1.4;
}
.flag-info {
    display:block; background:#1e3a5f; border-left:3px solid #38bdf8;
    border-radius:0 8px 8px 0; padding:.4rem .75rem; margin-bottom:.3rem;
    font-size:.82rem; color:#93c5fd; line-height:1.4;
}
.flag-none  { font-size:.82rem; color:#475569; font-style:italic; }
.sec-head {
    font-size:.7rem; font-weight:700; text-transform:uppercase;
    letter-spacing:.08em; color:#64748b;
    border-bottom:1px solid #334155; padding-bottom:.3rem; margin:1rem 0 .6rem 0;
}
.kw-chip {
    display:inline-block; background:#1e3a5f; color:#93c5fd;
    border:1px solid #1d4ed8; border-radius:4px;
    padding:.12rem .45rem; font-size:.74rem; font-weight:600; margin:.15rem;
}
.kw-chip-red {
    display:inline-block; background:#3b0e0e; color:#fca5a5;
    border:1px solid #7f1d1d; border-radius:4px;
    padding:.12rem .45rem; font-size:.74rem; font-weight:600; margin:.15rem;
}
.kw-chip-amber {
    display:inline-block; background:#2d1c04; color:#fde68a;
    border:1px solid #78350f; border-radius:4px;
    padding:.12rem .45rem; font-size:.74rem; font-weight:600; margin:.15rem;
}
[data-testid="stSidebar"]   { background:#0f172a !important; }
[data-testid="stExpander"]  { background:#1e293b !important; border:1px solid #334155 !important; border-radius:10px !important; }
[data-testid="metric-container"] { background:#1e293b; border:1px solid #334155; border-radius:10px; padding:.8rem 1rem; }
[data-testid="stTextInput"] input, textarea {
    background:#1e293b !important; border:1.5px solid #334155 !important;
    border-radius:10px !important; color:#f1f5f9 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Load model ─────────────────────────────────────────────────────────────────
from healthphish.explain import RiskExplainer           # noqa: E402
from healthphish.email_analyzer import analyse_email    # noqa: E402

@st.cache_resource(show_spinner="Loading model…")
def load_explainer():
    path = ROOT / "models" / "healthphish_model.joblib"
    return RiskExplainer(path) if path.exists() else None

ex = load_explainer()

# ── Helpers ────────────────────────────────────────────────────────────────────
def _cls(level: str) -> str:
    return {"Low": "low", "Medium": "medium", "High": "high"}.get(level, "low")

def score_gauge(score: float, level: str, label: str = "Overall Phishing Risk") -> str:
    pct = min(max(score, 0), 100)
    c = _cls(level)
    return f"""
    <div class="card">
      <div class="card-label">{label}</div>
      <div class="score-{c}">{pct:.1f}%</div>
      <div class="gauge-bg"><div class="gauge-{c}" style="width:{pct}%"></div></div>
      <span class="pill pill-{c}">{level} Risk</span>
    </div>"""

def render_indicators(indicators: list[str]) -> str:
    if not indicators:
        return '<span class="flag-none">No indicators.</span>'
    parts = []
    for ind in indicators:
        if ind.startswith("🚩"):
            parts.append(f'<span class="flag-red">{ind}</span>')
        elif ind.startswith("⚠️"):
            parts.append(f'<span class="flag-warn">{ind}</span>')
        elif ind.startswith("✅"):
            parts.append(f'<span class="flag-green">{ind}</span>')
        else:
            parts.append(f'<span class="flag-info">{ind}</span>')
    return "".join(parts)

def chips(words: list[str], kind: str = "info") -> str:
    if not words:
        return '<span class="flag-none">None detected</span>'
    cls = {"red": "kw-chip-red", "amber": "kw-chip-amber"}.get(kind, "kw-chip")
    return "".join(f'<span class="{cls}">{w}</span>' for w in words)

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>📧 Email Analyzer</h1>
  <p>Paste an email or upload a .eml file — extract embedded URLs, detect healthcare impersonation,
     urgency language and credential lures, then score every link with the HealthPhish X model.</p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📧 Email Analyzer")
    st.markdown("---")
    st.markdown("""
    <div style="font-size:.8rem;color:#94a3b8;line-height:1.8;">
    <b style="color:#e2e8f0;">What gets analysed</b><br>
    • Sender address &amp; domain<br>
    • Subject line<br>
    • Email body (plain + HTML)<br>
    • All embedded URLs<br><br>
    <b style="color:#e2e8f0;">URL scoring</b><br>
    Uses the same calibrated Random Forest and 46 lexical features as the URL Analyzer — fully offline.<br><br>
    <b style="color:#e2e8f0;">Limitations</b><br>
    Email content is never sent anywhere. Analysis is text-only; images and attachments are ignored.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    if ex:
        st.markdown(f"""
        <div style="font-size:.78rem;color:#64748b;">
        Model: <span style="color:#e2e8f0;font-weight:600;">{ex.model_name}</span><br>
        Calibrated: <span style="color:#e2e8f0;font-weight:600;">Yes (sigmoid)</span>
        </div>""", unsafe_allow_html=True)

if ex is None:
    st.error("No trained model found. Run `python -m healthphish.train` first.")
    st.stop()

# ── SAMPLE email ──────────────────────────────────────────────────────────────
SAMPLE_EMAIL = """\
From: "Apollo Hospitals Support" <noreply@apoll0-hospitals-support.top>
To: patient@gmail.com
Subject: URGENT: Your medical report is ready — verify your Aadhaar to download
Date: Mon, 28 Oct 2026 10:00:00 +0530
MIME-Version: 1.0
Content-Type: text/plain; charset=utf-8

Dear Patient,

Your lab report from Apollo Hospitals is ready for download. To access it, you must
verify your Aadhaar and OTP within 24 hours or the report will be deleted.

Click here to download your report:
  http://apoll0hospitals-report-download.top/verify-aadhaar?ref=12345

If you have questions, contact our helpline or visit our refund portal:
  https://free-health-checkup-ayushman-card-apply.top/update-kyc

Thank you,
Apollo Hospitals Team
"""

# ── Input section ──────────────────────────────────────────────────────────────
st.markdown("#### Input")

input_tab, upload_tab = st.tabs(["✏️  Paste email text", "📎  Upload .eml file"])

raw_input: str | bytes | None = None
is_eml = False

with input_tab:
    use_sample = st.checkbox("Load sample phishing email", value=False)
    default_text = SAMPLE_EMAIL if use_sample else st.session_state.get("email_text", "")
    email_text = st.text_area(
        "Paste your email here (headers + body, or body only)",
        value=default_text,
        height=260,
        placeholder="From: sender@example.com\nSubject: Your report is ready\n\nDear patient…",
        key="email_text_area",
    )
    if email_text.strip():
        raw_input = email_text
        st.session_state["email_text"] = email_text

with upload_tab:
    eml_file = st.file_uploader("Upload a .eml file", type=["eml"])
    if eml_file is not None:
        raw_input = eml_file.read()
        is_eml = True
        st.success(f"Loaded: {eml_file.name} ({len(raw_input):,} bytes)")

# ── Analyse ────────────────────────────────────────────────────────────────────
if raw_input:
    if not (isinstance(raw_input, bytes) or raw_input.strip()):
        st.warning("Nothing to analyse — paste some email content or upload a .eml file.")
        st.stop()

    with st.spinner("Analysing email…"):
        try:
            report = analyse_email(raw_input, ex, is_eml=is_eml)
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.stop()

    # ── Section 1: Overall risk ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Overall Assessment")

    ov_col, ind_col = st.columns([1, 2], gap="medium")
    with ov_col:
        st.markdown(
            score_gauge(report.overall_score, report.overall_level),
            unsafe_allow_html=True,
        )
        st.markdown(f"""
        <div class="card" style="margin-top:.4rem;">
          <div class="card-label">Verdict</div>
          <div style="font-size:.9rem;color:#cbd5e1;line-height:1.6;">
            {report.overall_verdict}
          </div>
        </div>""", unsafe_allow_html=True)

    with ind_col:
        st.markdown("""<div class="card">
          <div class="card-label">Key Indicators</div>""", unsafe_allow_html=True)
        st.markdown(render_indicators(report.indicators), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Section 2: Sender ────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📨 Sender Analysis")
    s = report.sender
    sa_col1, sa_col2, sa_col3 = st.columns(3, gap="medium")

    sa_col1.markdown(f"""
    <div class="card">
      <div class="card-label">From Header</div>
      <div style="font-size:.85rem;color:#e2e8f0;word-break:break-all;">
        {s.raw or '<i style="color:#475569">not found</i>'}
      </div>
      <div style="margin-top:.5rem;">
        <span class="domain-badge">{s.domain or '—'}</span>
      </div>
    </div>""", unsafe_allow_html=True)

    official_pill = (
        '<span class="pill pill-low" style="font-size:.72rem;">✅ Official domain</span>'
        if s.is_official else
        '<span class="pill pill-high" style="font-size:.72rem;">🚩 Not official</span>'
    )
    sa_col2.markdown(f"""
    <div class="card">
      <div class="card-label">Domain Status</div>
      {official_pill}
      <div style="margin-top:.7rem;font-size:.82rem;color:#94a3b8;">
        Brand similarity: <span style="color:#e2e8f0;font-weight:600;">{s.brand_sim:.0f}%</span>
        to <span style="color:#7dd3fc;">{s.closest_brand or '—'}</span>
      </div>
      <div style="font-size:.82rem;color:#94a3b8;margin-top:.3rem;">
        Edit distance: <span style="color:#e2e8f0;font-weight:600;">{s.brand_edit}</span>
      </div>
    </div>""", unsafe_allow_html=True)

    spoof_flags = []
    if s.display_name_spoofs_brand:
        spoof_flags.append("Display name contains brand name")
    if s.domain_spoofs_brand:
        spoof_flags.append("Domain contains brand token")
    if s.suspicious_tld:
        spoof_flags.append(f"Suspicious TLD (.{s.domain.rsplit('.', 1)[-1]})")

    sa_col3.markdown(f"""
    <div class="card">
      <div class="card-label">Spoofing Signals</div>
      {''.join(f'<span class="flag-red">{f}</span>' for f in spoof_flags)
        if spoof_flags else '<span class="flag-none">None detected</span>'}
    </div>""", unsafe_allow_html=True)

    if s.notes:
        for note in s.notes:
            st.markdown(f'<span class="flag-warn">{note}</span>', unsafe_allow_html=True)

    # ── Section 3: Keywords ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🔍 Body Content Analysis")

    kw_c1, kw_c2, kw_c3 = st.columns(3, gap="medium")

    kw_c1.markdown(f"""
    <div class="card">
      <div class="card-label">🚨 Urgency / Lure Keywords ({len(report.urgency_keywords)})</div>
      {chips(report.urgency_keywords, 'red')}
    </div>""", unsafe_allow_html=True)

    kw_c2.markdown(f"""
    <div class="card">
      <div class="card-label">🔐 Credential / Sensitive Keywords ({len(report.sensitive_keywords)})</div>
      {chips(report.sensitive_keywords, 'amber')}
    </div>""", unsafe_allow_html=True)

    kw_c3.markdown(f"""
    <div class="card">
      <div class="card-label">🏥 Healthcare Keywords ({len(report.health_keywords)})</div>
      {chips(report.health_keywords, 'info')}
    </div>""", unsafe_allow_html=True)

    # ── Section 4: URLs ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(f"### 🔗 Embedded URLs ({len(report.url_results)})")

    if not report.url_results:
        st.info("No URLs were extracted from this email.")
    else:
        # Summary table
        summary_rows = []
        for r in report.url_results:
            level_emoji = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(r.risk_level, "")
            summary_rows.append({
                "URL": r.url,
                "Domain": r.registered_domain,
                "Risk %": r.risk_score,
                "Level": f"{level_emoji} {r.risk_level}",
                "Verdict": r.verdict,
            })

        df_urls = pd.DataFrame(summary_rows)

        def _hl_row(row):
            if "High"   in str(row["Level"]): bg = "#1c0a0a"
            elif "Medium" in str(row["Level"]): bg = "#1c1208"
            else: bg = "#052e16"
            return [f"background-color:{bg}"] * len(row)

        st.dataframe(
            df_urls.style.apply(_hl_row, axis=1),
            hide_index=True,
            width="stretch",
            height=min(60 + len(df_urls) * 38, 400),
        )

        # Per-URL detail cards
        st.markdown("#### Per-URL Detail")
        for i, r in enumerate(report.url_results):
            c = _cls(r.risk_level)
            with st.expander(
                f"{'🔴' if r.risk_level=='High' else '🟡' if r.risk_level=='Medium' else '🟢'}"
                f"  {r.url[:80]}{'…' if len(r.url) > 80 else ''}"
                f"  —  {r.risk_score:.1f}% {r.risk_level}",
                expanded=(r.risk_level == "High" and i == 0),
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
                      <div style="margin-top:.6rem;">
                        <span class="domain-badge">{r.registered_domain}</span>
                      </div>
                    </div>""", unsafe_allow_html=True)
                with d2:
                    red_html = "".join(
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

    # ── Section 6: Email-level What-if ──────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🔬 Email What-if")
    st.markdown("""
    <div class="card" style="margin-bottom:.8rem;">
      <span style="color:#94a3b8;font-size:.88rem;">
        How much would the <b style="color:#e2e8f0;">overall email risk</b> drop
        if specific signals were cleaned up? Each scenario changes one aspect of
        the email — the sender, the URLs, or the body language — and recalculates
        the combined risk score.<br>
        <span style="color:#64748b;">
          Sensitivity analysis only. Results show model behaviour, not a safety guarantee.
        </span>
      </span>
    </div>""", unsafe_allow_html=True)

    from healthphish.email_analyzer import whatif_email, EmailWhatIfRow

    with st.spinner("Running email what-if scenarios…"):
        wi_rows = whatif_email(report, ex)

    # ── Scenario table ────────────────────────────────────────────────────
    wi_data = []
    for row in wi_rows:
        if not row.applicable:
            continue
        emoji = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}.get(row.new_level, "")
        wi_data.append({
            "Scenario":    row.scenario,
            "What changes": row.description,
            "New score":   f"{row.new_score:.1f}%",
            "Δ pts":       f"{row.delta:+.1f}",
            "Level":       f"{emoji} {row.new_level}",
        })

    if wi_data:
        df_wi = pd.DataFrame(wi_data)

        def _wi_email_color(row):
            lvl = row["Level"]
            if "High"   in lvl: bg = "#1c0a0a"
            elif "Medium" in lvl: bg = "#1c1208"
            else: bg = "#052e16"
            return [f"background-color:{bg}"] * len(row)

        st.dataframe(
            df_wi.style.apply(_wi_email_color, axis=1),
            hide_index=True,
            width="stretch",
            height=min(44 + len(df_wi) * 38, 420),
        )

        # ── Delta bar chart ───────────────────────────────────────────────
        applicable = [r for r in wi_rows if r.applicable and r.scenario != "Original email"]
        if applicable:
            import pandas as _pd
            chart_df = _pd.DataFrame({
                "Scenario": [r.scenario for r in applicable],
                "Risk score": [r.new_score for r in applicable],
            }).set_index("Scenario")
            st.caption("Risk score per scenario (lower is better):")
            st.bar_chart(chart_df["Risk score"], height=220, width="stretch")

        # ── Best-case callout ─────────────────────────────────────────────
        best_row = min((r for r in wi_rows if r.applicable), key=lambda r: r.new_score)
        if best_row.delta < -5:
            st.markdown(
                f'<span class="flag-green">💡 <b>Best scenario:</b> "{best_row.scenario}" '
                f'drops the overall risk by <b>{abs(best_row.delta):.1f} pts</b> — '
                f'from {report.overall_score:.1f}% ({report.overall_level}) '
                f'to {best_row.new_score:.1f}% ({best_row.new_level}).</span>',
                unsafe_allow_html=True,
            )

        # ── Contribution breakdown ────────────────────────────────────────
        with st.expander("📐 How the overall score is calculated"):
            st.markdown("""
            The overall email risk score combines three weighted signals:

            | Signal | Weight | What it measures |
            |---|---|---|
            | **Highest URL risk** | 50% | Probability of the most suspicious embedded URL |
            | **Sender suspicion** | 25% | Non-official domain + suspicious TLD + brand spoofing |
            | **Body keywords** | 25% | Count of urgency, sensitive and healthcare keywords |

            The What-if scenarios above isolate each signal so you can see which
            one is driving the score the most.
            """)

    # ── Section 7: URL What-if ──────────────────────────────────────────────
    if report.url_results:
        st.markdown("---")
        st.markdown("### 🧪 URL What-if")
        st.markdown("""
        <div class="card" style="margin-bottom:.8rem;">
          <span style="color:#94a3b8;font-size:.88rem;">
            Pick any URL found in this email and study how its risk score changes
            when you apply edits — switching to HTTPS, dropping subdomains, correcting
            the domain to the nearest official brand, etc.<br>
            <span style="color:#64748b;">Results show model sensitivity, not a safety guarantee.</span>
          </span>
        </div>""", unsafe_allow_html=True)

        from healthphish.whatif import SCENARIOS, whatif_features, whatif_scenarios

        # URL selector — default to the highest-risk URL
        url_options = [r.url for r in report.url_results]
        default_idx = max(range(len(report.url_results)),
                         key=lambda i: report.url_results[i].risk_score)
        wi_url = st.selectbox(
            "Select a URL to explore",
            url_options,
            index=default_idx,
            key="wi_url_select",
        )

        chosen = st.multiselect(
            "URL-level edits to test",
            list(SCENARIOS),
            default=list(SCENARIOS),
            format_func=lambda k: SCENARIOS[k][0],
            key="wi_scenarios",
        )

        if wi_url:
            with st.spinner("Running scenarios…"):
                df_wi = whatif_scenarios(ex, wi_url, chosen)

            if len(df_wi) > 1:
                show = df_wi.assign(
                    risk_pct   = (df_wi["risk"] * 100).round(1),
                    change_pts = (df_wi["delta"] * 100).round(1),
                )[["scenario", "url", "risk_pct", "change_pts", "level"]]
                show.columns = ["Scenario", "Resulting URL", "Risk %", "Δ pts", "Level"]

                def _wi_color(row):
                    bg = {"Low": "#052e16", "Medium": "#1c1208", "High": "#1c0a0a"}.get(row["Level"], "")
                    return [f"background-color:{bg}" if bg else ""] * len(row)

                st.dataframe(
                    show.style.apply(_wi_color, axis=1),
                    hide_index=True,
                    width="stretch",
                    height=min(40 + len(show) * 38, 420),
                )
                st.bar_chart(
                    df_wi.set_index("scenario")["risk"],
                    height=200,
                    width="stretch",
                )

                # highlight best edit
                best = df_wi[df_wi["delta"] == df_wi["delta"].min()].iloc[0]
                if best["delta"] < -0.05:
                    st.markdown(
                        f'<span class="flag-green">💡 Best fix: <b>{best["scenario"]}</b> '
                        f'→ drops risk by {abs(best["delta"]*100):.1f} pts to '
                        f'{best["risk"]*100:.1f}% ({best["level"]})</span>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("None of the selected edits apply to this URL.")

            # ── Feature-level overrides ────────────────────────────────────
            st.markdown("---")
            st.markdown("**Feature-level overrides** — adjust individual signals to see their effect")
            st.caption("Features are treated independently. Use for sensitivity analysis only.")

            base = ex.vector(wi_url).iloc[0]
            fc1, fc2, fc3, fc4 = st.columns(4)
            ov = {}
            ov["has_https"]          = int(fc1.checkbox("Uses HTTPS",         value=bool(base["has_https"]),         key="wi_https"))
            ov["suspicious_tld"]     = int(fc2.checkbox("Abused TLD",         value=bool(base["suspicious_tld"]),    key="wi_tld"))
            ov["is_official_domain"] = int(fc3.checkbox("Is official domain", value=bool(base["is_official_domain"]),key="wi_official"))
            ov["has_at_symbol"]      = int(fc4.checkbox("Has @ symbol",       value=bool(base["has_at_symbol"]),     key="wi_at"))

            fc5, fc6, fc7, fc8 = st.columns(4)
            ov["num_subdomains"] = fc5.slider("Subdomain levels",         0, 6,  int(base["num_subdomains"]), key="wi_subs")
            ov["urgency_kw"]     = fc6.slider("Urgency keywords",         0, 5,  int(base["urgency_kw"]),     key="wi_urg")
            ov["sensitive_kw"]   = fc7.slider("Sensitive keywords",       0, 5,  int(base["sensitive_kw"]),   key="wi_sens")
            ov["brand_min_edit"] = fc8.slider("Edits from nearest brand", 0, 15, int(base["brand_min_edit"]), key="wi_edit")

            changed = {k: v for k, v in ov.items() if float(v) != float(base.get(k, v))}
            if changed:
                r_wi = whatif_features(ex, wi_url, changed)
                wm1, wm2, wm3 = st.columns(3)
                wm1.metric("Original risk", f"{r_wi['base_risk']:.1%}")
                wm2.metric("What-if risk",  f"{r_wi['new_risk']:.1%}",
                          f"{r_wi['delta']*100:+.1f} pts", delta_color="inverse")
                wm3.metric("Risk level",    r_wi["level"])
            else:
                st.caption("Adjust a control above to see the effect.")

    # ── Section 8: Raw parsed info ───────────────────────────────────────────
    with st.expander("📋 Parsed email metadata"):
        meta_rows = [
            ("From",    report.parsed.from_header or "—"),
            ("Subject", report.parsed.subject     or "—"),
            ("URLs found", str(len(report.parsed.urls))),
            ("Plain-text body length", f"{len(report.parsed.text_body)} chars"),
            ("HTML body length",       f"{len(report.parsed.html_body)} chars"),
        ]
        st.table(pd.DataFrame(meta_rows, columns=["Field", "Value"]))

    # ── Download report ──────────────────────────────────────────────────────
    import json as _json
    report_dict = {
        "overall_score":   report.overall_score,
        "overall_level":   report.overall_level,
        "overall_verdict": report.overall_verdict,
        "sender_domain":   report.sender.domain,
        "sender_is_official": report.sender.is_official,
        "urgency_keywords":   report.urgency_keywords,
        "sensitive_keywords": report.sensitive_keywords,
        "health_keywords":    report.health_keywords,
        "urls": [
            {"url": r.url, "risk_score": r.risk_score, "risk_level": r.risk_level,
             "registered_domain": r.registered_domain}
            for r in report.url_results
        ],
        "indicators": report.indicators,
    }
    st.download_button(
        "⬇️  Download analysis report (JSON)",
        data=_json.dumps(report_dict, indent=2),
        file_name="healthphish_email_report.json",
        mime="application/json",
    )
