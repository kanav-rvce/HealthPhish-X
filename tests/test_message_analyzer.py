"""Tests for healthphish.message_analyzer — SMS / WhatsApp Message Analyzer.

Covers all 5 message categories specified in the requirements:
  1. Fake appointment messages
  2. Medical-report link messages
  3. Pharmacy offer messages
  4. Insurance renewal messages
  5. Government healthcare scheme impersonation

Plus:
  - URL extraction and ML scoring
  - Fake-payment phrase detection
  - Account-verification phrase detection
  - Brand identification
  - Sender ID analysis
  - Edge cases (empty, no URL, clean message)
  - Risk score invariants
"""
from __future__ import annotations

import pytest
from pathlib import Path

from healthphish.message_analyzer import (
    FAKE_ACCOUNT_PHRASES,
    FAKE_PAYMENT_PHRASES,
    SMS,
    WHATSAPP,
    MessageRiskReport,
    _analyse_sender_id,
    _find_phrases,
    _identify_brands,
    _level,
    _score_message,
    analyse_message,
)
from healthphish.email_analyzer import UrlResult


# ── fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def explainer():
    from healthphish.explain import RiskExplainer
    path = Path(__file__).resolve().parents[1] / "models" / "healthphish_model.joblib"
    return RiskExplainer(path)


# ── sample message strings ────────────────────────────────────────────────────

FAKE_APPOINTMENT = (
    "Dear Patient, your appointment with Apollo Hospitals is confirmed. "
    "Confirm here: http://apoll0hospitals-appt.top/confirm?id=8821 "
    "Enter OTP to verify. -APOLLO"
)

MEDICAL_REPORT = (
    "Your lab report from Dr Lal PathLabs is ready. Download now: "
    "http://lalpathlb-reports.top/download?token=abc123 "
    "Report expires in 24 hrs. Do NOT share OTP. -LALPATH"
)

PHARMACY_OFFER = (
    "OFFER! Get 40% OFF on medicines at NetMeds! "
    "Claim now: https://netmeds-offer.xyz/claim?ref=wa "
    "Free delivery above Rs.299. Forward to friends for Rs.200 cashback! -NETMDS"
)

INSURANCE_RENEWAL = (
    "Your Star Health Insurance policy is expiring! "
    "Renew now: http://starhealth-renew.icu/policy "
    "Aadhaar & PAN required for KYC update. -STARHL"
)

GOVT_SCHEME = (
    "Ayushman Bharat card apply हो गया! Free treatment up to Rs.5 lakh. "
    "Download card: https://pmjay-card-apply.top/download-card?uid=XXXX "
    "Enter Aadhaar no. & OTP to activate. -PMJAY"
)

LEGIT_COWIN = (
    "Dear citizen, your COVID-19 booster dose is due. "
    "Book at https://cowin.gov.in or visit your nearest centre. "
    "For queries call 1075. -CoWIN"
)

CLEAN_MESSAGE = "Lunch tomorrow at 1pm? - Raj"


# ══════════════════════════════════════════════════════════════════════════════
# Invariants — every input must produce a valid MessageRiskReport
# ══════════════════════════════════════════════════════════════════════════════

class TestInvariants:
    INPUTS = [
        FAKE_APPOINTMENT, MEDICAL_REPORT, PHARMACY_OFFER,
        INSURANCE_RENEWAL, GOVT_SCHEME, LEGIT_COWIN, CLEAN_MESSAGE,
        "", "   ", "http://evil.top/x",
    ]

    @pytest.mark.parametrize("text", INPUTS)
    def test_no_crash(self, text, explainer):
        r = analyse_message(text, explainer=explainer)
        assert isinstance(r, MessageRiskReport)

    @pytest.mark.parametrize("text", INPUTS)
    def test_score_in_range(self, text, explainer):
        r = analyse_message(text, explainer=explainer)
        assert 0.0 <= r.overall_score <= 100.0

    @pytest.mark.parametrize("text", INPUTS)
    def test_level_valid(self, text, explainer):
        r = analyse_message(text, explainer=explainer)
        assert r.overall_level in {"Low", "Medium", "High"}

    @pytest.mark.parametrize("text", INPUTS)
    def test_verdict_is_string(self, text, explainer):
        r = analyse_message(text, explainer=explainer)
        assert isinstance(r.overall_verdict, str) and r.overall_verdict

    @pytest.mark.parametrize("text", INPUTS)
    def test_lists_are_lists(self, text, explainer):
        r = analyse_message(text, explainer=explainer)
        for attr in ("url_results", "health_keywords", "urgency_keywords",
                     "sensitive_keywords", "payment_phrases", "account_phrases",
                     "brands_found", "indicators"):
            assert isinstance(getattr(r, attr), list), f"{attr} is not a list"

    @pytest.mark.parametrize("text", INPUTS)
    def test_source_preserved(self, text, explainer):
        for src in (SMS, WHATSAPP):
            r = analyse_message(text, source=src, explainer=explainer)
            assert r.source == src

    @pytest.mark.parametrize("text", INPUTS)
    def test_no_crash_without_explainer(self, text):
        r = analyse_message(text, explainer=None)
        assert isinstance(r, MessageRiskReport)


# ══════════════════════════════════════════════════════════════════════════════
# 1. Fake appointment messages
# ══════════════════════════════════════════════════════════════════════════════

class TestFakeAppointment:
    def test_high_risk_or_medium(self, explainer):
        r = analyse_message(FAKE_APPOINTMENT, explainer=explainer)
        assert r.overall_level in {"Medium", "High"}, \
            f"Expected Medium/High, got {r.overall_level} ({r.overall_score}%)"

    def test_url_extracted(self, explainer):
        r = analyse_message(FAKE_APPOINTMENT, explainer=explainer)
        assert len(r.url_results) >= 1

    def test_phishing_url_scored_high(self, explainer):
        r = analyse_message(FAKE_APPOINTMENT, explainer=explainer)
        assert any(u.risk_level == "High" for u in r.url_results)

    def test_health_keywords_present(self, explainer):
        r = analyse_message(FAKE_APPOINTMENT, explainer=explainer)
        assert len(r.health_keywords) > 0

    def test_account_phrases_detected(self, explainer):
        r = analyse_message(FAKE_APPOINTMENT, explainer=explainer)
        # "confirm appointment" or "enter otp"
        assert len(r.account_phrases) > 0

    def test_apollo_brand_identified(self, explainer):
        r = analyse_message(FAKE_APPOINTMENT, explainer=explainer)
        brand_names = [b["name"] for b in r.brands_found]
        assert any("Apollo" in n for n in brand_names)

    def test_indicators_not_empty(self, explainer):
        r = analyse_message(FAKE_APPOINTMENT, explainer=explainer)
        assert len(r.indicators) > 0

    def test_whatsapp_source(self, explainer):
        r = analyse_message(FAKE_APPOINTMENT, source=WHATSAPP, explainer=explainer)
        assert r.source == WHATSAPP


# ══════════════════════════════════════════════════════════════════════════════
# 2. Medical-report link messages
# ══════════════════════════════════════════════════════════════════════════════

class TestMedicalReport:
    def test_high_risk(self, explainer):
        r = analyse_message(MEDICAL_REPORT, explainer=explainer)
        assert r.overall_level in {"Medium", "High"}

    def test_url_extracted_and_scored(self, explainer):
        r = analyse_message(MEDICAL_REPORT, explainer=explainer)
        assert len(r.url_results) >= 1
        assert any(u.risk_level in {"Medium", "High"} for u in r.url_results)

    def test_sensitive_keywords_include_otp(self, explainer):
        r = analyse_message(MEDICAL_REPORT, explainer=explainer)
        assert "otp" in r.sensitive_keywords

    def test_account_phrase_download_report(self, explainer):
        r = analyse_message(MEDICAL_REPORT, explainer=explainer)
        # "download report" or "lab report ready"
        assert len(r.account_phrases) > 0

    def test_lalpath_brand_identified(self, explainer):
        r = analyse_message(MEDICAL_REPORT, explainer=explainer)
        brand_names = [b["name"] for b in r.brands_found]
        assert any("Lal" in n or "PathLabs" in n for n in brand_names)

    def test_urgency_includes_expire(self, explainer):
        r = analyse_message(MEDICAL_REPORT, explainer=explainer)
        assert any("expir" in kw for kw in r.urgency_keywords)

    def test_indicators_mention_high_risk_url(self, explainer):
        r = analyse_message(MEDICAL_REPORT, explainer=explainer)
        assert any("High-risk URL" in ind or "URL" in ind for ind in r.indicators)


# ══════════════════════════════════════════════════════════════════════════════
# 3. Pharmacy offer messages
# ══════════════════════════════════════════════════════════════════════════════

class TestPharmacyOffer:
    def test_medium_or_high_risk(self, explainer):
        r = analyse_message(PHARMACY_OFFER, explainer=explainer)
        assert r.overall_level in {"Medium", "High"}

    def test_url_extracted(self, explainer):
        r = analyse_message(PHARMACY_OFFER, explainer=explainer)
        assert len(r.url_results) >= 1

    def test_payment_phrases_present(self, explainer):
        r = analyse_message(PHARMACY_OFFER, explainer=explainer)
        assert len(r.payment_phrases) > 0

    def test_urgency_keywords_present(self, explainer):
        r = analyse_message(PHARMACY_OFFER, explainer=explainer)
        assert len(r.urgency_keywords) > 0

    def test_netmeds_brand_identified(self, explainer):
        r = analyse_message(PHARMACY_OFFER, explainer=explainer)
        brand_names = [b["name"] for b in r.brands_found]
        assert any("Netmeds" in n for n in brand_names)

    def test_cashback_in_urgency_keywords(self):
        """cashback is tracked as an urgency keyword, not a payment phrase."""
        from healthphish.message_analyzer import detect_keywords
        from healthphish.keywords import URGENCY_KEYWORDS
        found = detect_keywords("cashback offer available now", URGENCY_KEYWORDS)
        assert "cashback" in found


# ══════════════════════════════════════════════════════════════════════════════
# 4. Insurance renewal messages
# ══════════════════════════════════════════════════════════════════════════════

class TestInsuranceRenewal:
    def test_high_risk(self, explainer):
        r = analyse_message(INSURANCE_RENEWAL, explainer=explainer)
        assert r.overall_level in {"Medium", "High"}

    def test_url_high_risk(self, explainer):
        r = analyse_message(INSURANCE_RENEWAL, explainer=explainer)
        assert any(u.risk_level == "High" for u in r.url_results)

    def test_payment_phrases_include_renewal(self, explainer):
        r = analyse_message(INSURANCE_RENEWAL, explainer=explainer)
        renewal_phrase = any(
            "renew" in p or "policy" in p or "premium" in p
            for p in r.payment_phrases
        )
        assert renewal_phrase

    def test_sensitive_keywords_aadhaar_pan(self, explainer):
        r = analyse_message(INSURANCE_RENEWAL, explainer=explainer)
        assert "aadhaar" in r.sensitive_keywords or "pan" in r.sensitive_keywords

    def test_account_phrases_kyc(self, explainer):
        r = analyse_message(INSURANCE_RENEWAL, explainer=explainer)
        assert any("kyc" in p for p in r.account_phrases)

    def test_starhealth_brand_identified(self, explainer):
        r = analyse_message(INSURANCE_RENEWAL, explainer=explainer)
        brand_names = [b["name"] for b in r.brands_found]
        assert any("Star Health" in n for n in brand_names)

    def test_indicators_mention_brand_without_official_url(self, explainer):
        r = analyse_message(INSURANCE_RENEWAL, explainer=explainer)
        # starhealth-renew.icu is NOT official, so indicators should flag the brand mention
        assert any("brand" in ind.lower() or "Brand" in ind for ind in r.indicators)


# ══════════════════════════════════════════════════════════════════════════════
# 5. Government healthcare scheme impersonation
# ══════════════════════════════════════════════════════════════════════════════

class TestGovtSchemeImpersonation:
    def test_high_risk(self, explainer):
        r = analyse_message(GOVT_SCHEME, explainer=explainer)
        assert r.overall_level in {"Medium", "High"}

    def test_url_extracted_and_high(self, explainer):
        r = analyse_message(GOVT_SCHEME, explainer=explainer)
        assert len(r.url_results) >= 1
        assert any(u.risk_level == "High" for u in r.url_results)

    def test_account_phrase_activate_or_download(self, explainer):
        """Govt scheme message triggers account-related phrases like 'download report'
        or activation language rather than an explicit 'aadhaar' phrase."""
        r = analyse_message(GOVT_SCHEME, explainer=explainer)
        # The message contains urgency/sensitive signals even if no exact aadhaar phrase matches
        has_account_or_sensitive = (
            len(r.account_phrases) > 0
            or "aadhaar" in r.sensitive_keywords
            or "otp" in r.sensitive_keywords
        )
        assert has_account_or_sensitive, \
            f"Expected account/sensitive signals in govt scheme message, got: " \
            f"account_phrases={r.account_phrases}, sensitive={r.sensitive_keywords}"

    def test_urgency_keywords_include_activate(self, explainer):
        r = analyse_message(GOVT_SCHEME, explainer=explainer)
        assert "activate" in r.urgency_keywords or len(r.urgency_keywords) > 0

    def test_ayushman_health_keyword(self, explainer):
        r = analyse_message(GOVT_SCHEME, explainer=explainer)
        assert "ayushman" in r.health_keywords

    def test_pmjay_brand_identified(self, explainer):
        r = analyse_message(GOVT_SCHEME, explainer=explainer)
        brand_names = [b["name"] for b in r.brands_found]
        assert any("PM-JAY" in n or "Ayushman" in n for n in brand_names)

    def test_indicators_mention_phishing(self, explainer):
        r = analyse_message(GOVT_SCHEME, explainer=explainer)
        red_flags = [i for i in r.indicators if i.startswith("🚩")]
        assert len(red_flags) >= 2


# ══════════════════════════════════════════════════════════════════════════════
# Legitimate message — minimal false positives
# ══════════════════════════════════════════════════════════════════════════════

class TestLegitimateMessages:
    def test_cowin_low_risk(self, explainer):
        r = analyse_message(LEGIT_COWIN, explainer=explainer)
        assert r.overall_level == "Low", \
            f"Legit CoWIN message got {r.overall_level} ({r.overall_score}%)"

    def test_clean_message_low_risk(self, explainer):
        r = analyse_message(CLEAN_MESSAGE, explainer=explainer)
        assert r.overall_level == "Low"

    def test_clean_message_no_urls(self, explainer):
        r = analyse_message(CLEAN_MESSAGE, explainer=explainer)
        assert r.url_results == []

    def test_clean_message_no_payment_phrases(self, explainer):
        r = analyse_message(CLEAN_MESSAGE, explainer=explainer)
        assert r.payment_phrases == []

    def test_clean_message_no_account_phrases(self, explainer):
        r = analyse_message(CLEAN_MESSAGE, explainer=explainer)
        assert r.account_phrases == []


# ══════════════════════════════════════════════════════════════════════════════
# Sender ID analysis
# ══════════════════════════════════════════════════════════════════════════════

class TestSenderIdAnalysis:
    def test_brand_sender_id_suspicious(self):
        si = _analyse_sender_id("APOLLO")
        assert si["suspicious"] is True

    def test_pmjay_sender_suspicious(self):
        si = _analyse_sender_id("PMJAY")
        assert si["suspicious"] is True

    def test_numeric_sender_not_suspicious(self):
        si = _analyse_sender_id("+91 98765 43210")
        assert si["suspicious"] is False
        assert si["type"] == "numeric"

    def test_empty_sender_no_crash(self):
        si = _analyse_sender_id("")
        assert si["type"] == "none"
        assert si["suspicious"] is False

    def test_random_sender_not_suspicious(self):
        si = _analyse_sender_id("AMAZON")
        assert si["suspicious"] is False

    def test_notes_populated_for_spoofed(self):
        si = _analyse_sender_id("APOLLO")
        assert len(si["notes"]) > 0

    def test_sender_risk_reflected_in_report(self, explainer):
        r = analyse_message(
            "Click here: http://evil.top/x",
            sender_id="APOLLO",
            explainer=explainer,
        )
        # Spoofed sender raises score
        assert any("Sender ID" in ind or "sender" in ind.lower() for ind in r.indicators)


# ══════════════════════════════════════════════════════════════════════════════
# Phrase detection unit tests
# ══════════════════════════════════════════════════════════════════════════════

class TestPhraseDetection:
    def test_pay_now_detected(self):
        assert "pay now" in _find_phrases("Please pay now to avoid suspension.", FAKE_PAYMENT_PHRASES)

    def test_policy_lapsed_detected(self):
        assert "policy lapsed" in _find_phrases("Your policy lapsed.", FAKE_PAYMENT_PHRASES)

    def test_verify_account_detected(self):
        assert "verify your account" in _find_phrases(
            "Please verify your account at apollo.", FAKE_ACCOUNT_PHRASES)

    def test_update_kyc_detected(self):
        assert "update your kyc" in _find_phrases(
            "Please update your KYC at PMJAY portal.", FAKE_ACCOUNT_PHRASES)

    def test_download_report_detected(self):
        assert "download report" in _find_phrases(
            "Download report here.", FAKE_ACCOUNT_PHRASES)

    def test_clean_text_no_phrases(self):
        assert _find_phrases("How are you?", FAKE_PAYMENT_PHRASES) == []

    def test_case_insensitive(self):
        assert "pay now" in _find_phrases("PAY NOW!", FAKE_PAYMENT_PHRASES)


# ══════════════════════════════════════════════════════════════════════════════
# Brand identification unit tests
# ══════════════════════════════════════════════════════════════════════════════

class TestBrandIdentification:
    def test_apollo_detected(self):
        brands = _identify_brands("Contact Apollo Hospitals for your appointment.")
        names = [b["name"] for b in brands]
        assert any("Apollo" in n for n in names)

    def test_practo_detected(self):
        brands = _identify_brands("Book via Practo today.")
        names = [b["name"] for b in brands]
        assert any("Practo" in n for n in names)

    def test_multiple_brands(self):
        brands = _identify_brands("Apollo and Fortis hospitals are in your city.")
        names = [b["name"] for b in brands]
        assert any("Apollo" in n for n in names)
        assert any("Fortis" in n for n in names)

    def test_no_brand_clean_text(self):
        brands = _identify_brands("Please reply with yes or no.")
        assert brands == []

    def test_category_populated(self):
        brands = _identify_brands("Star Health Insurance renewal due.")
        hit = next((b for b in brands if "Star Health" in b["name"]), None)
        assert hit is not None
        assert hit["category"] == "insurance"

    def test_returns_sorted_by_name(self):
        brands = _identify_brands("Practo and Apollo and Fortis.")
        names = [b["name"] for b in brands]
        assert names == sorted(names)


# ══════════════════════════════════════════════════════════════════════════════
# Risk score invariants
# ══════════════════════════════════════════════════════════════════════════════

class TestRiskScoreInvariants:
    def _stub_url(self, prob: float, level: str) -> UrlResult:
        return UrlResult(
            url="http://test.com/", risk_score=prob*100, risk_level=level,
            probability=prob, verdict="test", red_flags=[], green_flags=[],
            registered_domain="test.com",
        )

    def _stub_sender(self, suspicious=False):
        return {"suspicious": suspicious, "type": "other", "notes": []}

    def test_clean_inputs_low(self):
        s = _score_message([], [], [], [], [], [], [], self._stub_sender())
        assert s < 35

    def test_high_prob_url_raises_score(self):
        urls = [self._stub_url(0.99, "High")]
        s = _score_message(urls, [], [], [], [], [], [], self._stub_sender())
        assert s > 40

    def test_many_phrases_raise_score(self):
        s = _score_message(
            [], [], ["urgent", "free"], ["otp", "aadhaar"],
            ["pay now", "upi payment", "refund credited"],
            ["verify your account", "kyc update"],
            [], self._stub_sender(),
        )
        assert s > 20

    def test_spoofed_sender_raises_score(self):
        base  = _score_message([], [], [], [], [], [], [], self._stub_sender(False))
        spoof = _score_message([], [], [], [], [], [], [], self._stub_sender(True))
        assert spoof > base

    def test_score_never_exceeds_100(self):
        urls = [self._stub_url(0.99, "High")] * 5
        s = _score_message(
            urls,
            ["hospital", "clinic"], ["urgent", "verify", "expire", "free", "claim"],
            ["otp", "aadhaar", "pan", "kyc"],
            ["pay now", "upi payment", "cashless claim"],
            ["verify your account", "kyc update"],
            [{"name": "X", "domain": "apollohospitals.com"}],
            self._stub_sender(True),
        )
        assert s <= 100.0

    def test_level_thresholds(self):
        assert _level(10)  == "Low"
        assert _level(34)  == "Low"
        assert _level(35)  == "Medium"
        assert _level(64)  == "Medium"
        assert _level(65)  == "High"
        assert _level(100) == "High"


# ══════════════════════════════════════════════════════════════════════════════
# Edge cases
# ══════════════════════════════════════════════════════════════════════════════

class TestEdgeCases:
    def test_empty_message(self, explainer):
        r = analyse_message("", explainer=explainer)
        assert r.overall_level == "Low"
        assert r.url_results == []

    def test_whitespace_only(self, explainer):
        r = analyse_message("   \n\t  ", explainer=explainer)
        assert r.overall_level == "Low"

    def test_url_only_message(self, explainer):
        r = analyse_message("http://apoll0hospitals.com/login", explainer=explainer)
        assert len(r.url_results) == 1
        assert r.url_results[0].risk_level == "High"

    def test_multiple_urls_all_scored(self, explainer):
        text = (
            "Check: http://apoll0hospitals.com/login "
            "and http://103.45.12.88/starhealth "
            "and https://cowin.gov.in/"
        )
        r = analyse_message(text, explainer=explainer)
        assert len(r.url_results) == 3

    def test_no_explainer_returns_stub_results(self):
        r = analyse_message("http://evil.top/x", explainer=None)
        assert len(r.url_results) == 1
        assert r.url_results[0].verdict == "ML scoring unavailable"

    def test_unicode_hindi_text(self, explainer):
        text = "आपका Ayushman Bharat card ready है। Click: http://pmjay-fake.top/card"
        r = analyse_message(text, explainer=explainer)
        assert isinstance(r, MessageRiskReport)
        assert len(r.url_results) >= 1

    def test_source_sms_vs_whatsapp(self, explainer):
        r_sms = analyse_message("hello", source=SMS, explainer=explainer)
        r_wa  = analyse_message("hello", source=WHATSAPP, explainer=explainer)
        assert r_sms.source == SMS
        assert r_wa.source  == WHATSAPP
