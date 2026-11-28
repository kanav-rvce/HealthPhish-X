"""Shared SMS / WhatsApp message-analysis engine for HealthPhish X.

Analyses pasted or uploaded message text from SMS or WhatsApp.
Everything is offline — no live integration, no network calls.

Reuses:
  - email_analyzer.extract_urls_from_text  — URL extraction
  - email_analyzer.detect_keywords         — keyword matching via kw_present
  - email_analyzer.assess_urls             — per-URL ML scoring via RiskExplainer
  - features.brand_similarity              — brand impersonation detection
  - keywords.*                             — keyword / TLD lists
  - brands.*                               — BRANDS, BRAND_TOKENS, OFFICIAL_DOMAINS

Public API
----------
analyse_message(
    text:        str,
    source:      str   = "SMS",       # "SMS" or "WhatsApp"
    sender_id:   str   = "",          # optional phone number or sender name
    explainer         = None,         # RiskExplainer instance (required for URL scoring)
) -> MessageRiskReport
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .brands import BRAND_BY_DOMAIN, BRAND_TOKENS, BRANDS, OFFICIAL_DOMAINS
from .email_analyzer import assess_urls, detect_keywords, extract_urls_from_text
from .features import brand_similarity, parse_url
from .keywords import (
    HEALTH_KEYWORDS,
    SENSITIVE_KEYWORDS,
    SHORTENERS,
    SUSPICIOUS_TLDS,
    URGENCY_KEYWORDS,
    kw_present,
)

# ── Source constants ──────────────────────────────────────────────────────────
SMS       = "SMS"
WHATSAPP  = "WhatsApp"
SOURCES   = (SMS, WHATSAPP)

# ── Fake-payment & account-verification phrases ───────────────────────────────
# These go beyond single-keyword matching — they are multi-word patterns
# that appear specifically in healthcare phishing SMS/WhatsApp messages.
FAKE_PAYMENT_PHRASES: list[str] = [
    # Payment lures
    "pay now", "payment failed", "payment due", "amount due",
    "transaction failed", "refund initiated", "refund credited",
    "cashless claim", "claim amount", "claim approved", "claim pending",
    "insurance premium", "premium due", "premium expired",
    "policy lapsed", "policy expired", "policy renewal",
    "renew now", "renew today", "renew policy",
    "add money", "add funds", "wallet recharge",
    "upi payment", "upi id", "upi link",
    "pay via upi", "scan and pay", "scan to pay",
    "google pay", "phone pe", "paytm link",
    # Government benefit / cashback lures
    "free treatment", "free checkup", "free medicine",
    "government benefit", "government scheme", "pm scheme",
    "ayushman benefit", "ayushman card", "health card free",
    "claim your benefit", "claim now", "avail benefit",
]

FAKE_ACCOUNT_PHRASES: list[str] = [
    # Account / identity verification
    "verify your account", "verify account", "account verify",
    "verify your identity", "identity verification",
    "verify your aadhaar", "link your aadhaar", "aadhaar link",
    "verify your pan", "pan verification", "pan link",
    "update your kyc", "kyc update", "kyc pending", "kyc verification",
    "update your details", "update details",
    "account suspended", "account blocked", "account deactivated",
    "account expir", "activate your account",
    "re-verify", "reverify",
    "confirm your otp", "enter otp", "share otp",
    "do not share otp", "never share otp",
    "login credentials", "reset password", "forgot password",
    "new login detected", "suspicious login",
    "abha id", "health id",
    # Medical-record / appointment impersonation
    "download report", "view report", "lab report ready",
    "test report", "medical report",
    "appointment confirm", "confirm appointment", "book appointment",
    "appointment reminder", "appointment cancelled",
    "doctor available", "consult now", "teleconsult",
]

# ── Suspicious sender-ID patterns ────────────────────────────────────────────
# Indian bulk-SMS sender IDs are 6-char alphanumeric. These patterns look official.
_SUSPICIOUS_SENDER_RE = re.compile(
    r"^(APOLLO|APOLLO[A-Z]{1,3}|FORTIS|PRACTO|PMJAY[A-Z]{0,2}|"
    r"AIIMS[A-Z]{0,2}|MEDANT|NIVA|COWIN[A-Z]{0,2}|"
    r"HDFCER|ICICI[A-Z]{0,2}|STARHL|AYUSHM|ABDM[A-Z]{0,2}|"
    r"HEALTH|MEDHLP|HOSPITALX|DOCHLP|LABHLP|RXHLP)$",
    re.IGNORECASE,
)

_NUMERIC_SENDER_RE = re.compile(r"^\+?\d[\d\s\-()]{6,}$")   # phone numbers


# ── Helpers ────────────────────────────────────────────────────────────────────

def _tokens_set(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if t}


def _find_phrases(text: str, phrases: list[str]) -> list[str]:
    """Case-insensitive phrase matching; returns each matched phrase once."""
    t = text.lower()
    return sorted({p for p in phrases if p in t})


def _identify_brands(text: str) -> list[dict]:
    """Find healthcare brands mentioned in the message text.

    Returns a list of dicts: {name, category, is_official_mention, token}
    sorted by name.  Checks brand tokens against the lowercased flat text.
    """
    flat = re.sub(r"[^a-z0-9]", "", text.lower())
    results: dict[str, dict] = {}
    for brand in BRANDS:
        for tok in brand["tokens"]:
            if tok in flat:
                results[brand["name"]] = {
                    "name":     brand["name"],
                    "category": brand["category"],
                    "domain":   brand["domain"],
                    "token":    tok,
                    "is_official_mention": False,  # text mention only; URLs determine this
                }
                break
    # Also check by brand label (first domain label)
    for brand in BRANDS:
        label = brand["domain"].split(".")[0]
        if label in flat and brand["name"] not in results:
            results[brand["name"]] = {
                "name":     brand["name"],
                "category": brand["category"],
                "domain":   brand["domain"],
                "token":    label,
                "is_official_mention": False,
            }
    return sorted(results.values(), key=lambda b: b["name"])


def _analyse_sender_id(sender_id: str) -> dict:
    """Analyse a sender ID / phone number for suspicion signals."""
    if not sender_id:
        return {"raw": "", "type": "none", "suspicious": False, "notes": []}

    s = sender_id.strip()
    notes: list[str] = []

    if _NUMERIC_SENDER_RE.match(s):
        # Numeric senders are often legitimate personal numbers; WhatsApp usually shows these
        return {"raw": s, "type": "numeric", "suspicious": False, "notes": []}

    if _SUSPICIOUS_SENDER_RE.match(s):
        notes.append(
            f"Sender ID '{s}' mimics a known healthcare organisation. "
            f"Indian bulk-SMS operators can register arbitrary 6-char IDs; "
            f"receiving such an ID does not confirm the message is genuine."
        )
        return {"raw": s, "type": "spoofed_brand", "suspicious": True, "notes": notes}

    # Check if the sender ID contains any brand token
    flat = re.sub(r"[^a-z0-9]", "", s.lower())
    if any(t in flat for t in BRAND_TOKENS):
        notes.append(
            f"Sender ID '{s}' contains a known healthcare brand token. "
            f"Verify the message through the official brand's website."
        )
        return {"raw": s, "type": "brand_token", "suspicious": True, "notes": notes}

    # Short alpha sender — could be anything
    if re.match(r"^[A-Za-z]{3,6}$", s):
        return {"raw": s, "type": "alpha", "suspicious": False, "notes": []}

    return {"raw": s, "type": "other", "suspicious": False, "notes": []}


# ── Risk scoring ──────────────────────────────────────────────────────────────

def _score_message(
    url_results:     list,           # list[UrlResult] from assess_urls
    health_kw:       list[str],
    urgency_kw:      list[str],
    sensitive_kw:    list[str],
    payment_phrases: list[str],
    account_phrases: list[str],
    brands_found:    list[dict],
    sender_info:     dict,
) -> float:
    """Weighted 0-100 risk score.

    Weights:
      URL risk (max over all URLs)  50 %
      Text signals                  35 %
      Sender ID                     15 %
    """
    # ── URL component ─────────────────────────────────────────────────────────
    url_prob = max((r.probability for r in url_results), default=0.0)

    # ── Text component ────────────────────────────────────────────────────────
    text_score = 0.0
    text_score += min(len(urgency_kw)      * 0.12, 0.36)
    text_score += min(len(sensitive_kw)    * 0.12, 0.36)
    text_score += min(len(payment_phrases) * 0.15, 0.45)
    text_score += min(len(account_phrases) * 0.15, 0.45)
    # brands mentioned without a corresponding official URL raise suspicion
    unofficial_brand_mentions = len([
        b for b in brands_found
        if not any(r.registered_domain == b["domain"] for r in url_results)
    ])
    text_score += min(unofficial_brand_mentions * 0.10, 0.30)
    text_score = min(text_score, 1.0)

    # ── Sender component ──────────────────────────────────────────────────────
    sender_score = 0.3 if sender_info.get("suspicious") else 0.0

    combined = 0.50 * url_prob + 0.35 * text_score + 0.15 * sender_score
    return round(min(combined * 100, 100.0), 1)


def _level(score: float) -> str:
    if score < 35:  return "Low"
    if score < 65:  return "Medium"
    return "High"


# ── Indicator builder ─────────────────────────────────────────────────────────

def _build_indicators(
    url_results:     list,
    health_kw:       list[str],
    urgency_kw:      list[str],
    sensitive_kw:    list[str],
    payment_phrases: list[str],
    account_phrases: list[str],
    brands_found:    list[dict],
    sender_info:     dict,
    source:          str,
) -> list[str]:
    inds: list[str] = []

    # Sender
    if sender_info.get("suspicious"):
        for note in sender_info["notes"]:
            inds.append(f"🚩 {note}")
    elif sender_info.get("type") == "numeric" and source == SMS:
        inds.append(
            "ℹ️ Message received from a numeric phone number. "
            "Healthcare organisations typically use named alpha sender IDs for SMS."
        )

    # URLs
    if not url_results:
        inds.append("ℹ️ No URLs found in this message.")
    else:
        high  = [r for r in url_results if r.risk_level == "High"]
        med   = [r for r in url_results if r.risk_level == "Medium"]
        short = [r for r in url_results if r.registered_domain in SHORTENERS]
        if high:
            inds.append(f"🚩 {len(high)} High-risk URL(s) detected in the message.")
        if med:
            inds.append(f"⚠️ {len(med)} Medium-risk URL(s) detected.")
        if short:
            inds.append(
                f"🚩 {len(short)} shortened URL(s) detected ({', '.join(r.url for r in short[:2])}). "
                f"Shortened links hide the real destination."
            )
        if not high and not med:
            inds.append("✅ All embedded URLs scored Low risk.")

    # Payment / account phrases
    if payment_phrases:
        inds.append(
            f"🚩 Fake-payment or financial-lure language detected: "
            f"{', '.join(payment_phrases[:4])}{'…' if len(payment_phrases) > 4 else ''}."
        )
    if account_phrases:
        inds.append(
            f"🚩 Account-verification or credential-harvesting phrases detected: "
            f"{', '.join(account_phrases[:4])}{'…' if len(account_phrases) > 4 else ''}."
        )

    # Urgency / sensitive keywords
    if urgency_kw:
        inds.append(
            f"🚩 Urgency / lure language: "
            f"{', '.join(urgency_kw[:5])}{'…' if len(urgency_kw) > 5 else ''}."
        )
    if sensitive_kw:
        inds.append(
            f"🚩 Sensitive / credential keywords: "
            f"{', '.join(sensitive_kw[:5])}{'…' if len(sensitive_kw) > 5 else ''}."
        )

    # Brand mentions without official URLs
    unofficial = [
        b for b in brands_found
        if not any(r.registered_domain == b["domain"] for r in url_results)
    ]
    if unofficial:
        names = ", ".join(b["name"] for b in unofficial[:3])
        inds.append(
            f"🚩 Healthcare brand(s) mentioned ({names}) but no official URL was found. "
            f"Phishing messages often name trusted brands without linking to their real sites."
        )

    # Health keywords (informational)
    if health_kw:
        inds.append(
            f"ℹ️ Healthcare-related keywords present: "
            f"{', '.join(health_kw[:5])}{'…' if len(health_kw) > 5 else ''}."
        )

    return inds


# ── Public dataclasses ────────────────────────────────────────────────────────

@dataclass
class MessageRiskReport:
    # Inputs
    text:            str
    source:          str            # SMS / WhatsApp
    sender_id:       str

    # Sender analysis
    sender_info:     dict           # from _analyse_sender_id

    # URL results
    url_results:     list           # list[UrlResult] from assess_urls

    # Keyword / phrase analysis
    health_keywords:    list[str]
    urgency_keywords:   list[str]
    sensitive_keywords: list[str]
    payment_phrases:    list[str]
    account_phrases:    list[str]

    # Brand mentions in text
    brands_found:    list[dict]

    # Overall risk
    overall_score:   float
    overall_level:   str            # Low / Medium / High
    overall_verdict: str

    # Explanation
    indicators:      list[str]


# ── Main entry point ──────────────────────────────────────────────────────────

def analyse_message(
    text:      str,
    source:    str = SMS,
    sender_id: str = "",
    explainer        = None,
) -> MessageRiskReport:
    """Analyse a pasted SMS or WhatsApp message.

    Parameters
    ----------
    text      : Raw message text. Never fetched or executed.
    source    : "SMS" or "WhatsApp".
    sender_id : Optional phone number or sender name shown by the app.
    explainer : RiskExplainer instance (required for URL scoring).
                If None, URLs are extracted but not ML-scored.

    Returns
    -------
    MessageRiskReport with all signals and a plain-language verdict.
    """
    text = (text or "").strip()

    # 1. URL extraction
    urls = extract_urls_from_text(text)

    # 2. URL scoring
    if explainer is not None and urls:
        url_results = assess_urls(urls, explainer)
    else:
        # Build minimal UrlResult stubs so callers get a consistent shape
        from .email_analyzer import UrlResult
        url_results = [
            UrlResult(
                url=u, risk_score=0.0, risk_level="Low",
                probability=0.0, verdict="ML scoring unavailable",
                red_flags=[], green_flags=[],
                registered_domain=parse_url(u).registered,
            )
            for u in urls
        ]

    # 3. Keyword detection
    health_kw    = detect_keywords(text, HEALTH_KEYWORDS)
    urgency_kw   = detect_keywords(text, URGENCY_KEYWORDS)
    sensitive_kw = detect_keywords(text, SENSITIVE_KEYWORDS)

    # 4. Phrase detection
    payment_phrases = _find_phrases(text, FAKE_PAYMENT_PHRASES)
    account_phrases = _find_phrases(text, FAKE_ACCOUNT_PHRASES)

    # 5. Brand identification
    brands_found = _identify_brands(text)

    # 6. Sender analysis
    sender_info = _analyse_sender_id(sender_id)

    # 7. Risk score
    score = _score_message(
        url_results, health_kw, urgency_kw, sensitive_kw,
        payment_phrases, account_phrases, brands_found, sender_info,
    )
    level = _level(score)
    verdicts = {
        "Low":    "Message appears low-risk — no strong phishing indicators detected.",
        "Medium": "Message has suspicious signals — do not click links without verifying the sender.",
        "High":   "Message shows strong phishing indicators — do not click links, share details or make payments.",
    }

    # 8. Indicators
    indicators = _build_indicators(
        url_results, health_kw, urgency_kw, sensitive_kw,
        payment_phrases, account_phrases, brands_found, sender_info, source,
    )

    return MessageRiskReport(
        text=text, source=source, sender_id=sender_id,
        sender_info=sender_info,
        url_results=url_results,
        health_keywords=health_kw,
        urgency_keywords=urgency_kw,
        sensitive_keywords=sensitive_kw,
        payment_phrases=payment_phrases,
        account_phrases=account_phrases,
        brands_found=brands_found,
        overall_score=score,
        overall_level=level,
        overall_verdict=verdicts[level],
        indicators=indicators,
    )
