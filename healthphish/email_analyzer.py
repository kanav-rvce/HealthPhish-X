"""Email phishing analysis for HealthPhish X.

Parses raw email text or .eml bytes, extracts:
  - Sender address and domain
  - Subject line
  - Plain-text and HTML body
  - All embedded URLs (deduplicated, preserving order)

Then reuses the existing feature-extraction pipeline and RiskExplainer to:
  - Score every embedded URL with the calibrated Random Forest
  - Detect healthcare keywords, urgency phrases and sensitive phrases in the body
  - Analyse sender-domain similarity against known healthcare brands
  - Produce an overall email risk assessment with plain-language indicators

No new ML model is trained. The existing model is used as-is.
"""
from __future__ import annotations

import email
import email.policy
import html
import re
from dataclasses import dataclass, field
from email.headerregistry import Address
from pathlib import Path
from typing import Optional
from urllib.parse import unquote

from .brands import BRAND_LABELS, OFFICIAL_DOMAINS
from .features import brand_similarity, parse_url
from .keywords import (
    HEALTH_KEYWORDS, SENSITIVE_KEYWORDS, SUSPICIOUS_TLDS, URGENCY_KEYWORDS, kw_present,
)

# ── URL extraction ─────────────────────────────────────────────────────────────
# Matches http(s):// URLs; also catches bare www. links and mailto: for flagging.
# The domain part accepts non-ASCII characters so that Unicode/IDN homograph URLs
# (e.g. https://аpollohospitals.com/ with Cyrillic 'а') are still extracted and scored.
_URL_RE = re.compile(
    r"https?://[^\s\"'<>\[\](){},;\\]+"              # standard http/https (including unicode domains)
    r"|www\.[^\s\"'<>\[\](){},;\\]{4,}",             # bare www. links
    re.IGNORECASE,
)

# HTML href/src attributes
_HREF_RE = re.compile(r'href=["\']([^"\']+)["\']', re.IGNORECASE)
_SRC_RE  = re.compile(r'src=["\']([^"\']+)["\']',  re.IGNORECASE)


def _clean_url(u: str) -> str:
    """Strip trailing punctuation left by the regex."""
    return u.rstrip(".,;:!?)")


def extract_urls_from_text(text: str) -> list[str]:
    """Extract and deduplicate URLs from plain text, preserving first-seen order."""
    seen: dict[str, None] = {}
    for m in _URL_RE.finditer(text):
        u = _clean_url(m.group(0))
        if not u.startswith("http"):
            u = "http://" + u
        seen[u] = None
    return list(seen)


def extract_urls_from_html(html_body: str) -> list[str]:
    """Extract URLs from href/src attributes and inline text of an HTML body."""
    seen: dict[str, None] = {}
    for pat in (_HREF_RE, _SRC_RE):
        for m in pat.finditer(html_body):
            u = _clean_url(unquote(m.group(1)))
            if u.startswith(("http://", "https://", "www.")):
                if not u.startswith("http"):
                    u = "http://" + u
                seen[u] = None
    # also scan decoded plain text of HTML
    plain = re.sub(r"<[^>]+>", " ", html_body)
    plain = html.unescape(plain)
    for u in extract_urls_from_text(plain):
        seen[u] = None
    return list(seen)


# ── Keyword detection ─────────────────────────────────────────────────────────

def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t}


def detect_keywords(text: str, kw_list: list[str]) -> list[str]:
    """Return sorted list of keywords from kw_list found in text."""
    t = text.lower()
    toks = _tokens(t)
    return sorted({kw for kw in kw_list if kw_present(t, kw, toks)})


# ── Sender-domain analysis ────────────────────────────────────────────────────

@dataclass
class SenderAnalysis:
    raw: str                          # full From: header value
    display_name: str                 # display name part
    address: str                      # addr-spec  e.g. noreply@pmjay-helpdesk.top
    local: str                        # local part e.g. noreply
    domain: str                       # domain     e.g. pmjay-helpdesk.top
    is_official: bool                 # domain in the known official allowlist
    brand_sim: float                  # fuzzy similarity to closest brand label (0-100)
    brand_edit: int                   # raw edit distance to closest brand label
    closest_brand: str                # name of closest brand
    suspicious_tld: bool              # TLD in the abuse list
    display_name_spoofs_brand: bool   # display name contains a known brand token
    domain_spoofs_brand: bool         # domain contains brand token but is not official
    notes: list[str] = field(default_factory=list)


def _parse_address(from_header: str) -> tuple[str, str]:
    """Return (display_name, addr_spec) from a From: header value."""
    from_header = (from_header or "").strip()
    try:
        msg = email.message_from_string(f"From: {from_header}",
                                        policy=email.policy.default)
        addr_obj = msg["from"]
        if addr_obj:
            addresses = list(addr_obj.addresses)
            if addresses:
                a = addresses[0]
                return str(a.display_name), str(a.addr_spec)
    except Exception:
        pass
    # Fallback: simple regex
    m = re.search(r"<([^>]+)>", from_header)
    if m:
        display = re.sub(r"<[^>]+>", "", from_header).strip().strip('"\'')
        return display, m.group(1).strip()
    if "@" in from_header:
        return "", from_header.strip()
    return from_header, ""


def _brand_tokens_in_text(text: str) -> bool:
    """True if any brand token appears in text (case-insensitive)."""
    from .brands import BRAND_TOKENS
    flat = text.lower().replace("-", "").replace(".", "").replace(" ", "")
    return any(t in flat for t in BRAND_TOKENS)


def analyse_sender(from_header: str) -> SenderAnalysis:
    display, addr = _parse_address(from_header)
    if "@" in addr:
        local, domain = addr.rsplit("@", 1)
    else:
        local, domain = addr, addr

    domain = domain.lower().strip()
    p = parse_url("http://" + domain)
    reg = p.registered  # e.g. pmjay-helpdesk.top
    label = p.label     # e.g. pmjay-helpdesk → checked against brand labels

    is_official = reg in OFFICIAL_DOMAINS
    sim, edit, closest = brand_similarity(label)

    tld = domain.rsplit(".", 1)[-1] if "." in domain else ""
    suspicious_tld = tld in SUSPICIOUS_TLDS

    display_name_spoofs = _brand_tokens_in_text(display) if display else False
    domain_spoofs = (not is_official) and _brand_tokens_in_text(domain)

    notes: list[str] = []
    if display_name_spoofs and not is_official:
        notes.append(
            f"Display name '{display}' contains a known healthcare brand name "
            f"but the sending domain '{domain}' is not an official domain."
        )
    if sim >= 80 and not is_official:
        notes.append(
            f"Sending domain '{domain}' is {sim:.0f}% similar to the brand "
            f"'{closest}' but is not the official domain."
        )
    if suspicious_tld:
        notes.append(f"Sending domain uses a TLD frequently abused in phishing (.{tld}).")

    return SenderAnalysis(
        raw=from_header, display_name=display, address=addr,
        local=local, domain=domain,
        is_official=is_official, brand_sim=sim, brand_edit=edit, closest_brand=closest,
        suspicious_tld=suspicious_tld,
        display_name_spoofs_brand=display_name_spoofs,
        domain_spoofs_brand=domain_spoofs,
        notes=notes,
    )


# ── Email parsing ─────────────────────────────────────────────────────────────

@dataclass
class ParsedEmail:
    from_header: str
    subject: str
    text_body: str      # concatenated plain-text parts
    html_body: str      # concatenated HTML parts
    body: str           # text_body if available, else HTML stripped to text
    urls: list[str]     # all URLs extracted from body, deduplicated
    raw_bytes: bytes    # original bytes (empty if parsed from text)


def _strip_html(h: str) -> str:
    h = re.sub(r"<style[^>]*>.*?</style>", " ", h, flags=re.DOTALL | re.IGNORECASE)
    h = re.sub(r"<script[^>]*>.*?</script>", " ", h, flags=re.DOTALL | re.IGNORECASE)
    h = re.sub(r"<[^>]+>", " ", h)
    return html.unescape(re.sub(r"\s+", " ", h)).strip()


def parse_email_bytes(raw: bytes) -> ParsedEmail:
    """Parse a raw .eml byte string into a ParsedEmail."""
    msg = email.message_from_bytes(raw, policy=email.policy.compat32)
    return _extract_from_message(msg, raw)


def parse_email_text(text: str) -> ParsedEmail:
    """Parse a pasted email string (with or without RFC headers) into a ParsedEmail."""
    raw = text.encode("utf-8", errors="replace")
    # If it looks like an RFC message (has From:/Subject: headers), parse properly.
    if re.match(r"(From:|Subject:|To:|Date:|MIME-Version:)", text.strip(), re.IGNORECASE):
        msg = email.message_from_string(text, policy=email.policy.compat32)
        return _extract_from_message(msg, raw)
    # Otherwise treat the whole thing as a plain body.
    return ParsedEmail(
        from_header="", subject="", text_body=text, html_body="",
        body=text, urls=extract_urls_from_text(text), raw_bytes=raw,
    )


def _decode_part(part) -> str:
    charset = part.get_content_charset() or "utf-8"
    payload = part.get_payload(decode=True)
    if not payload:
        return ""
    for enc in (charset, "utf-8", "latin-1"):
        try:
            text = payload.decode(enc)
            # email.message_from_string (compat32 policy) sometimes stores non-ASCII
            # characters as Python \uXXXX escape sequences in the decoded payload.
            # Convert them back to real Unicode so URL extraction works correctly.
            text = re.sub(
                r"\\u([0-9a-fA-F]{4})",
                lambda m: chr(int(m.group(1), 16)),
                text,
            )
            return text
        except (UnicodeDecodeError, LookupError):
            pass
    return payload.decode("utf-8", errors="replace")


def _extract_from_message(msg, raw: bytes) -> ParsedEmail:
    from_header = msg.get("From", "")
    subject     = msg.get("Subject", "")

    text_parts: list[str] = []
    html_parts: list[str] = []

    for part in msg.walk():
        ct = part.get_content_type()
        disp = str(part.get("Content-Disposition", ""))
        if "attachment" in disp:
            continue
        if ct == "text/plain":
            text_parts.append(_decode_part(part))
        elif ct == "text/html":
            html_parts.append(_decode_part(part))

    text_body = "\n".join(text_parts)
    html_body = "\n".join(html_parts)
    body = text_body if text_body.strip() else _strip_html(html_body)

    # Collect URLs from both representations
    seen: dict[str, None] = {}
    for u in extract_urls_from_text(text_body):
        seen[u] = None
    for u in extract_urls_from_html(html_body):
        seen[u] = None
    # Also scan the subject
    for u in extract_urls_from_text(subject):
        seen[u] = None

    return ParsedEmail(
        from_header=from_header, subject=subject,
        text_body=text_body, html_body=html_body, body=body,
        urls=list(seen), raw_bytes=raw,
    )


# ── URL assessment ────────────────────────────────────────────────────────────

@dataclass
class UrlResult:
    url: str
    risk_score: float       # 0-100
    risk_level: str         # Low / Medium / High
    probability: float      # 0-1
    verdict: str
    red_flags: list[dict]
    green_flags: list[dict]
    registered_domain: str


def assess_urls(urls: list[str], explainer) -> list[UrlResult]:
    """Score each URL using the existing RiskExplainer. Returns one UrlResult per URL."""
    results = []
    for u in urls:
        a = explainer.assess(u, top_k=4)
        results.append(UrlResult(
            url=u,
            risk_score=a["risk_score"],
            risk_level=a["risk_level"],
            probability=a["probability"],
            verdict=a["verdict"],
            red_flags=a["red_flags"],
            green_flags=a["green_flags"],
            registered_domain=a["registered_domain"],
        ))
    return results


# ── Overall email risk ────────────────────────────────────────────────────────

@dataclass
class EmailRiskReport:
    # Inputs
    parsed: ParsedEmail
    sender: SenderAnalysis

    # Body keyword analysis
    health_keywords: list[str]
    urgency_keywords: list[str]
    sensitive_keywords: list[str]

    # URL results
    url_results: list[UrlResult]

    # Overall score
    overall_score: float       # 0-100, weighted aggregate
    overall_level: str         # Low / Medium / High
    overall_verdict: str

    # Plain-language summary indicators
    indicators: list[str]


def _overall_level(score: float, low: float = 0.35, high: float = 0.65) -> str:
    pct = score / 100
    if pct < low:
        return "Low"
    if pct < high:
        return "Medium"
    return "High"


def _aggregate_score(
    sender: SenderAnalysis,
    url_results: list[UrlResult],
    health_kw: list[str],
    urgency_kw: list[str],
    sensitive_kw: list[str],
) -> float:
    """Weighted heuristic combining all signals into a 0-100 score.

    Weights (sum to 1.0):
      - Highest URL risk probability (0.50) — dominant signal
      - Sender-domain suspicion         (0.25)
      - Body keyword signals            (0.25)
    """
    # ── URL component (0.50) ──────────────────────────────────────────────────
    if url_results:
        max_prob = max(r.probability for r in url_results)
    else:
        max_prob = 0.0

    # ── Sender component (0.25) ───────────────────────────────────────────────
    sender_score = 0.0
    if sender.domain:
        if not sender.is_official:
            sender_score += 0.3
        if sender.suspicious_tld:
            sender_score += 0.3
        if sender.display_name_spoofs_brand:
            sender_score += 0.2
        if sender.domain_spoofs_brand:
            sender_score += 0.2
        # Near-miss brand similarity
        if sender.brand_sim >= 90 and not sender.is_official:
            sender_score += 0.3
        elif sender.brand_sim >= 70 and not sender.is_official:
            sender_score += 0.15
    sender_score = min(sender_score, 1.0)

    # ── Keyword component (0.25) ──────────────────────────────────────────────
    kw_score = 0.0
    kw_score += min(len(urgency_kw)   * 0.15, 0.45)
    kw_score += min(len(sensitive_kw) * 0.15, 0.45)
    kw_score += min(len(health_kw)    * 0.05, 0.20)
    kw_score = min(kw_score, 1.0)

    combined = 0.50 * max_prob + 0.25 * sender_score + 0.25 * kw_score
    return round(combined * 100, 1)


# ── Email-level What-if ───────────────────────────────────────────────────────

# Each scenario: (label, description, function that modifies (sender, url_results, urgency_kw, sensitive_kw))
# The function returns a dict of overridden values; None means "not applicable".

def _email_whatif_score(
    base_report: "EmailRiskReport",
    sender_override: SenderAnalysis | None = None,
    url_results_override: list[UrlResult] | None = None,
    urgency_kw_override: list[str] | None = None,
    sensitive_kw_override: list[str] | None = None,
    health_kw_override: list[str] | None = None,
) -> float:
    """Re-run _aggregate_score with some signals replaced. Used by whatif_email."""
    return _aggregate_score(
        sender_override   if sender_override   is not None else base_report.sender,
        url_results_override if url_results_override is not None else base_report.url_results,
        health_kw_override   if health_kw_override   is not None else base_report.health_keywords,
        urgency_kw_override  if urgency_kw_override  is not None else base_report.urgency_keywords,
        sensitive_kw_override if sensitive_kw_override is not None else base_report.sensitive_keywords,
    )


def _make_official_sender(base: SenderAnalysis) -> SenderAnalysis:
    """Synthetic sender that looks like a fully official, clean sender domain."""
    from .brands import OFFICIAL_DOMAINS
    # Pick the closest official domain by brand similarity
    from .features import brand_similarity as _bs
    _, _, closest_label = _bs(base.label if hasattr(base, "label") else base.domain.split(".")[0])
    official_domain = next(
        (d for d in OFFICIAL_DOMAINS if d.startswith(closest_label)), "apollohospitals.com"
    )
    return SenderAnalysis(
        raw=f"noreply@{official_domain}",
        display_name="", address=f"noreply@{official_domain}",
        local="noreply", domain=official_domain,
        is_official=True, brand_sim=100.0, brand_edit=0,
        closest_brand=closest_label,
        suspicious_tld=False,
        display_name_spoofs_brand=False,
        domain_spoofs_brand=False,
        notes=[],
    )


def _urls_all_https(url_results: list[UrlResult], explainer) -> list[UrlResult]:
    """Re-score every URL after switching it to HTTPS (if it wasn't already)."""
    from .whatif import whatif_scenarios
    new_results = []
    for r in url_results:
        if r.url.startswith("http://"):
            https_url = "https://" + r.url[7:]
            a = explainer.assess(https_url, top_k=0)
            new_results.append(UrlResult(
                url=https_url, risk_score=a["risk_score"], risk_level=a["risk_level"],
                probability=a["probability"], verdict=a["verdict"],
                red_flags=a["red_flags"], green_flags=a["green_flags"],
                registered_domain=a["registered_domain"],
            ))
        else:
            new_results.append(r)
    return new_results


def _urls_corrected_to_official(url_results: list[UrlResult], explainer) -> list[UrlResult]:
    """Re-score every URL after correcting it to the nearest official brand domain."""
    from .whatif import _fix_to_official, parse_url as _pu
    new_results = []
    for r in url_results:
        p = _pu(r.url)
        fixed = _fix_to_official(p)
        if fixed and fixed != r.url:
            a = explainer.assess(fixed, top_k=0)
            new_results.append(UrlResult(
                url=fixed, risk_score=a["risk_score"], risk_level=a["risk_level"],
                probability=a["probability"], verdict=a["verdict"],
                red_flags=a["red_flags"], green_flags=a["green_flags"],
                registered_domain=a["registered_domain"],
            ))
        else:
            new_results.append(r)
    return new_results


@dataclass
class EmailWhatIfRow:
    scenario: str           # human-readable label
    description: str        # what changed
    new_score: float        # 0-100
    delta: float            # new_score - base_score (negative = safer)
    new_level: str          # Low / Medium / High
    applicable: bool        # False if the edit doesn't apply to this email


def whatif_email(report: "EmailRiskReport", explainer) -> list[EmailWhatIfRow]:
    """Run all email-level what-if scenarios against a given report.

    Returns one EmailWhatIfRow per scenario, always including the original as row 0.
    """
    base = report.overall_score

    def _row(label: str, desc: str, new_score: float | None) -> EmailWhatIfRow:
        if new_score is None:
            return EmailWhatIfRow(label, desc, base, 0.0, report.overall_level, False)
        ns = round(new_score, 1)
        return EmailWhatIfRow(label, desc, ns, round(ns - base, 1),
                              _overall_level(ns), True)

    rows: list[EmailWhatIfRow] = [
        EmailWhatIfRow("Original email", "Baseline — no changes", base, 0.0,
                       report.overall_level, True)
    ]

    s = report.sender

    # ── Scenario 1: Sender uses an official domain ────────────────────────────
    if not s.is_official and s.domain:
        official_sender = _make_official_sender(s)
        rows.append(_row(
            "Sender uses official domain",
            f"Replace '{s.domain}' with the nearest official brand domain",
            _email_whatif_score(report, sender_override=official_sender),
        ))
    else:
        rows.append(_row("Sender uses official domain",
                         "Already sending from an official domain", None))

    # ── Scenario 2: Remove display-name brand spoofing ─────────────────────
    if s.display_name_spoofs_brand:
        clean_sender = SenderAnalysis(
            raw=s.raw, display_name="", address=s.address,
            local=s.local, domain=s.domain,
            is_official=s.is_official, brand_sim=s.brand_sim,
            brand_edit=s.brand_edit, closest_brand=s.closest_brand,
            suspicious_tld=s.suspicious_tld,
            display_name_spoofs_brand=False,
            domain_spoofs_brand=s.domain_spoofs_brand,
        )
        rows.append(_row(
            "Remove brand name from display name",
            "Strip the healthcare brand name from the From: display name",
            _email_whatif_score(report, sender_override=clean_sender),
        ))
    else:
        rows.append(_row("Remove brand name from display name",
                         "Display name does not contain a brand name", None))

    # ── Scenario 3: Switch all URLs to HTTPS ─────────────────────────────────
    http_urls = [r for r in report.url_results if r.url.startswith("http://")]
    if http_urls:
        https_results = _urls_all_https(report.url_results, explainer)
        rows.append(_row(
            "Switch all URLs to HTTPS",
            f"Re-score {len(http_urls)} URL(s) after adding HTTPS",
            _email_whatif_score(report, url_results_override=https_results),
        ))
    else:
        rows.append(_row("Switch all URLs to HTTPS",
                         "All URLs already use HTTPS", None))

    # ── Scenario 4: Correct all URLs to nearest official domain ──────────────
    if report.url_results:
        corrected = _urls_corrected_to_official(report.url_results, explainer)
        fixed_count = sum(1 for a, b in zip(report.url_results, corrected) if a.url != b.url)
        if fixed_count:
            rows.append(_row(
                "Correct URLs to official domains",
                f"Replace {fixed_count} URL(s) with the nearest official brand domain",
                _email_whatif_score(report, url_results_override=corrected),
            ))
        else:
            rows.append(_row("Correct URLs to official domains",
                             "No URLs could be corrected (too dissimilar from known brands)", None))
    else:
        rows.append(_row("Correct URLs to official domains",
                         "No URLs in email", None))

    # ── Scenario 5: Remove all urgency keywords ───────────────────────────────
    if report.urgency_keywords:
        rows.append(_row(
            "Remove urgency language",
            f"Zero out {len(report.urgency_keywords)} urgency keyword(s) from the body",
            _email_whatif_score(report, urgency_kw_override=[]),
        ))
    else:
        rows.append(_row("Remove urgency language",
                         "No urgency keywords detected", None))

    # ── Scenario 6: Remove all sensitive/credential keywords ─────────────────
    if report.sensitive_keywords:
        rows.append(_row(
            "Remove credential keywords",
            f"Zero out {len(report.sensitive_keywords)} credential/sensitive keyword(s)",
            _email_whatif_score(report, sensitive_kw_override=[]),
        ))
    else:
        rows.append(_row("Remove credential keywords",
                         "No credential keywords detected", None))

    # ── Scenario 7: Best case — all signals clean ────────────────────────────
    if report.url_results:
        corrected_all = _urls_corrected_to_official(report.url_results, explainer)
        corrected_https = _urls_all_https(corrected_all, explainer)
    else:
        corrected_https = []
    official_s = _make_official_sender(s) if not s.is_official and s.domain else s
    best_score = _email_whatif_score(
        report,
        sender_override=official_s,
        url_results_override=corrected_https if report.url_results else None,
        urgency_kw_override=[],
        sensitive_kw_override=[],
    )
    rows.append(_row(
        "Best case — all signals clean",
        "Official sender + corrected URLs + no urgency/credential language",
        best_score,
    ))

    return rows


def _build_indicators(
    sender: SenderAnalysis,
    url_results: list[UrlResult],
    health_kw: list[str],
    urgency_kw: list[str],
    sensitive_kw: list[str],
    parsed: ParsedEmail,
) -> list[str]:
    indicators: list[str] = []

    # Sender indicators
    if not sender.domain:
        indicators.append("⚠️ No sender domain could be extracted from the From header.")
    elif sender.is_official:
        indicators.append(
            f"✅ Sender domain '{sender.domain}' matches the official "
            f"'{sender.closest_brand}' domain."
        )
    else:
        if sender.brand_sim >= 80:
            indicators.append(
                f"🚩 Sender domain '{sender.domain}' is {sender.brand_sim:.0f}% similar "
                f"to the brand '{sender.closest_brand}' but is NOT the official domain — "
                f"possible impersonation."
            )
        if sender.display_name_spoofs_brand:
            indicators.append(
                f"🚩 Display name '{sender.display_name}' contains a known healthcare "
                f"brand name but the sending domain '{sender.domain}' is not official."
            )
        if sender.domain_spoofs_brand:
            indicators.append(
                f"🚩 Sending domain '{sender.domain}' contains a healthcare brand token "
                f"but is not the official domain."
            )
        if sender.suspicious_tld:
            tld = sender.domain.rsplit(".", 1)[-1]
            indicators.append(
                f"🚩 Sending domain uses the TLD '.{tld}' which is frequently abused in phishing."
            )

    # URL indicators
    if not url_results:
        indicators.append("ℹ️ No URLs were found in this email.")
    else:
        high_urls = [r for r in url_results if r.risk_level == "High"]
        med_urls  = [r for r in url_results if r.risk_level == "Medium"]
        if high_urls:
            indicators.append(
                f"🚩 {len(high_urls)} High-risk URL(s) detected in the email body."
            )
        if med_urls:
            indicators.append(
                f"⚠️ {len(med_urls)} Medium-risk URL(s) detected in the email body."
            )
        if not high_urls and not med_urls:
            indicators.append("✅ All embedded URLs scored Low risk.")

    # Keyword indicators
    if urgency_kw:
        indicators.append(
            f"🚩 Urgency/lure language detected in email body: "
            f"{', '.join(urgency_kw[:6])}{'…' if len(urgency_kw) > 6 else ''}."
        )
    if sensitive_kw:
        indicators.append(
            f"🚩 Credential/sensitive keywords detected in email body: "
            f"{', '.join(sensitive_kw[:6])}{'…' if len(sensitive_kw) > 6 else ''}."
        )
    if health_kw:
        indicators.append(
            f"ℹ️ Healthcare-related keywords found: "
            f"{', '.join(health_kw[:6])}{'…' if len(health_kw) > 6 else ''}."
        )

    # Subject-line indicators
    if parsed.subject:
        subj_lower = parsed.subject.lower()
        subj_toks  = {t for t in re.split(r"[^a-z0-9]+", subj_lower) if t}
        subj_urgent  = [kw for kw in URGENCY_KEYWORDS   if kw_present(subj_lower, kw, subj_toks)]
        subj_sensitive = [kw for kw in SENSITIVE_KEYWORDS if kw_present(subj_lower, kw, subj_toks)]
        if subj_urgent:
            indicators.append(
                f"🚩 Subject line contains urgency language: {', '.join(subj_urgent[:4])}."
            )
        if subj_sensitive:
            indicators.append(
                f"🚩 Subject line contains sensitive keywords: {', '.join(subj_sensitive[:4])}."
            )

    return indicators


def analyse_email(
    raw: str | bytes,
    explainer,
    is_eml: bool = False,
) -> EmailRiskReport:
    """Full email phishing analysis pipeline.

    Parameters
    ----------
    raw:        Raw email text (str) or .eml bytes (bytes).
    explainer:  A RiskExplainer instance (loaded once and cached).
    is_eml:     True if `raw` is .eml bytes, False if it is pasted text.

    Returns
    -------
    EmailRiskReport with all signals and the overall risk verdict.
    """
    # 1. Parse
    parsed = parse_email_bytes(raw) if is_eml else parse_email_text(
        raw if isinstance(raw, str) else raw.decode("utf-8", errors="replace")
    )

    # 2. Sender analysis
    sender = analyse_sender(parsed.from_header)

    # 3. Keyword detection (on combined body text)
    combined_text = f"{parsed.subject}\n{parsed.body}"
    health_kw    = detect_keywords(combined_text, HEALTH_KEYWORDS)
    urgency_kw   = detect_keywords(combined_text, URGENCY_KEYWORDS)
    sensitive_kw = detect_keywords(combined_text, SENSITIVE_KEYWORDS)

    # 4. URL scoring
    url_results = assess_urls(parsed.urls, explainer)

    # 5. Overall score + verdict
    score = _aggregate_score(sender, url_results, health_kw, urgency_kw, sensitive_kw)
    level = _overall_level(score)
    verdicts = {
        "Low":    "Email appears low-risk — no strong phishing signals detected.",
        "Medium": "Email has suspicious signals — verify before clicking any links.",
        "High":   "Email shows strong phishing indicators — do not click links or share personal details.",
    }

    # 6. Indicators
    inds = _build_indicators(sender, url_results, health_kw, urgency_kw, sensitive_kw, parsed)

    return EmailRiskReport(
        parsed=parsed, sender=sender,
        health_keywords=health_kw, urgency_keywords=urgency_kw, sensitive_keywords=sensitive_kw,
        url_results=url_results,
        overall_score=score, overall_level=level, overall_verdict=verdicts[level],
        indicators=inds,
    )
