"""Tests for healthphish.email_analyzer.

Covers:
  - URL extraction from plain text and HTML
  - .eml / pasted-text parsing
  - Sender analysis (official, spoofed, suspicious TLD, display-name spoof)
  - Healthcare / urgency / sensitive keyword detection
  - Overall risk aggregation
  - Full pipeline (analyse_email) with a real RiskExplainer
  - Edge cases: empty input, no URLs, no headers, malformed addresses
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from healthphish.email_analyzer import (
    EmailRiskReport,
    ParsedEmail,
    SenderAnalysis,
    _aggregate_score,
    _overall_level,
    analyse_email,
    analyse_sender,
    assess_urls,
    detect_keywords,
    extract_urls_from_html,
    extract_urls_from_text,
    parse_email_bytes,
    parse_email_text,
)


# ── fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def explainer():
    from healthphish.explain import RiskExplainer
    path = Path(__file__).resolve().parents[1] / "models" / "healthphish_model.joblib"
    return RiskExplainer(path)


# ── raw email strings used across tests ───────────────────────────────────────

PHISHING_EMAIL_TEXT = textwrap.dedent("""\
    From: "Apollo Hospitals Support" <noreply@apoll0-helpdesk.top>
    To: patient@gmail.com
    Subject: URGENT: Verify your Aadhaar to download your lab report
    Date: Mon, 28 Oct 2026 10:00:00 +0530
    MIME-Version: 1.0
    Content-Type: text/plain; charset=utf-8

    Dear Patient,

    Your lab report is ready. Verify your OTP and Aadhaar within 24 hours.
    Download here: http://apoll0hospitals-report-download.top/verify-aadhaar?ref=123
    Refund portal: https://free-health-checkup-ayushman-card-apply.top/update-kyc
    Contact us at: http://103.45.12.88:8080/starhealth/support

    Apollo Hospitals Team
""")

LEGIT_EMAIL_TEXT = textwrap.dedent("""\
    From: "Apollo Hospitals" <noreply@apollohospitals.com>
    To: patient@gmail.com
    Subject: Your appointment confirmation
    Date: Mon, 28 Oct 2026 09:00:00 +0530
    MIME-Version: 1.0
    Content-Type: text/plain; charset=utf-8

    Dear Patient,

    Your cardiology appointment has been confirmed.
    Visit us at https://www.apollohospitals.com/doctors/cardiology

    Thank you,
    Apollo Hospitals
""")

HTML_EMAIL_BYTES = textwrap.dedent("""\
    From: phisher@evil.top
    Subject: Claim your free health check-up
    MIME-Version: 1.0
    Content-Type: text/html; charset=utf-8

    <html><body>
    <p>Click <a href="http://free-health-checkup-ayushman-card-apply.top/update-kyc">here</a>
    to claim your free health check-up.</p>
    <img src="https://cdn.evil.top/tracker.png"/>
    </body></html>
""").encode("utf-8")

BODY_ONLY_TEXT = textwrap.dedent("""\
    Your ABHA health ID needs to be verified. Click below:
    https://pmjay-abhaid-enroll.top/register
    Please provide your Aadhaar number and OTP to proceed.
""")


# ══════════════════════════════════════════════════════════════════════════════
# 1. URL extraction
# ══════════════════════════════════════════════════════════════════════════════

class TestExtractUrlsFromText:
    def test_extracts_http_url(self):
        urls = extract_urls_from_text("Visit http://example.com/path for more info.")
        assert "http://example.com/path" in urls

    def test_extracts_https_url(self):
        urls = extract_urls_from_text("Go to https://apollohospitals.com/doctors today.")
        assert "https://apollohospitals.com/doctors" in urls

    def test_extracts_bare_www(self):
        urls = extract_urls_from_text("Visit www.hospital.in/book for an appointment.")
        assert any("hospital.in" in u for u in urls)

    def test_deduplicates_urls(self):
        text = "http://evil.top/x  and again  http://evil.top/x"
        urls = extract_urls_from_text(text)
        assert urls.count("http://evil.top/x") == 1

    def test_multiple_urls(self):
        text = "http://a.com/1 and https://b.org/2 and http://c.in/3"
        urls = extract_urls_from_text(text)
        assert len(urls) == 3

    def test_strips_trailing_punctuation(self):
        urls = extract_urls_from_text("See http://evil.top/path.")
        assert all(not u.endswith(".") for u in urls)

    def test_empty_text(self):
        assert extract_urls_from_text("") == []

    def test_no_urls(self):
        assert extract_urls_from_text("Hello, how are you?") == []

    def test_preserves_order(self):
        text = "http://first.com/ then http://second.com/"
        urls = extract_urls_from_text(text)
        assert urls[0] == "http://first.com/"
        assert urls[1] == "http://second.com/"


class TestExtractUrlsFromHtml:
    def test_href_extracted(self):
        html = '<a href="http://evil.top/login">Click here</a>'
        urls = extract_urls_from_html(html)
        assert "http://evil.top/login" in urls

    def test_src_extracted(self):
        html = '<img src="http://tracker.evil.top/px.png"/>'
        urls = extract_urls_from_html(html)
        assert any("tracker.evil.top" in u for u in urls)

    def test_inline_text_url(self):
        html = "<p>Go to https://apollohospitals.com/doctors</p>"
        urls = extract_urls_from_html(html)
        assert any("apollohospitals.com" in u for u in urls)

    def test_relative_href_ignored(self):
        html = '<a href="/relative/path">relative</a>'
        urls = extract_urls_from_html(html)
        assert not any(u.startswith("/") for u in urls)

    def test_deduplication(self):
        html = ('<a href="http://evil.top/x">1</a>'
                '<a href="http://evil.top/x">2</a>')
        urls = extract_urls_from_html(html)
        assert urls.count("http://evil.top/x") == 1

    def test_empty_html(self):
        assert extract_urls_from_html("") == []


# ══════════════════════════════════════════════════════════════════════════════
# 2. Email parsing
# ══════════════════════════════════════════════════════════════════════════════

class TestParseEmailText:
    def test_parses_from_header(self):
        p = parse_email_text(PHISHING_EMAIL_TEXT)
        assert "apoll0-helpdesk.top" in p.from_header.lower()

    def test_parses_subject(self):
        p = parse_email_text(PHISHING_EMAIL_TEXT)
        assert "aadhaar" in p.subject.lower() or "verify" in p.subject.lower()

    def test_extracts_urls(self):
        p = parse_email_text(PHISHING_EMAIL_TEXT)
        assert len(p.urls) >= 3
        assert any("apoll0hospitals" in u for u in p.urls)

    def test_body_only_no_headers(self):
        p = parse_email_text(BODY_ONLY_TEXT)
        assert p.from_header == ""
        assert p.subject == ""
        assert any("pmjay" in u for u in p.urls)

    def test_empty_text(self):
        p = parse_email_text("")
        assert p.from_header == ""
        assert p.urls == []

    def test_no_crash_on_garbage(self):
        for bad in ["\x00\x01\x02", "not an email at all", "   "]:
            p = parse_email_text(bad)
            assert isinstance(p, ParsedEmail)

    def test_legit_email_urls(self):
        p = parse_email_text(LEGIT_EMAIL_TEXT)
        assert any("apollohospitals.com" in u for u in p.urls)


class TestParseEmailBytes:
    def test_parses_html_email(self):
        p = parse_email_bytes(HTML_EMAIL_BYTES)
        assert any("ayushman" in u.lower() for u in p.urls)

    def test_html_body_extracted(self):
        p = parse_email_bytes(HTML_EMAIL_BYTES)
        assert "<html>" in p.html_body.lower() or len(p.html_body) > 0

    def test_subject_extracted(self):
        p = parse_email_bytes(HTML_EMAIL_BYTES)
        assert "health" in p.subject.lower()

    def test_no_crash_on_empty(self):
        p = parse_email_bytes(b"")
        assert isinstance(p, ParsedEmail)


# ══════════════════════════════════════════════════════════════════════════════
# 3. Sender analysis
# ══════════════════════════════════════════════════════════════════════════════

class TestAnalyseSender:
    def test_official_domain_detected(self):
        s = analyse_sender("Apollo Hospitals <noreply@apollohospitals.com>")
        assert s.is_official is True
        assert s.domain == "apollohospitals.com"

    def test_display_name_and_address_extracted(self):
        s = analyse_sender('"Apollo Hospitals" <noreply@apollohospitals.com>')
        assert "apollo" in s.display_name.lower()
        assert s.address == "noreply@apollohospitals.com"

    def test_spoofed_domain_not_official(self):
        s = analyse_sender("Apollo Hospitals <noreply@apoll0-helpdesk.top>")
        assert s.is_official is False

    def test_brand_similarity_on_spoofed_domain(self):
        s = analyse_sender("noreply@apoll0hospitals.com")
        assert s.brand_sim > 80
        assert s.is_official is False

    def test_suspicious_tld_flagged(self):
        s = analyse_sender("support@pmjay-helpdesk.top")
        assert s.suspicious_tld is True

    def test_display_name_spoof_flagged(self):
        s = analyse_sender('"Apollo Hospitals" <noreply@random-spam.xyz>')
        assert s.display_name_spoofs_brand is True
        assert s.is_official is False

    def test_domain_spoof_flagged(self):
        s = analyse_sender("noreply@apollo-helpdesk.icu")
        assert s.domain_spoofs_brand is True

    def test_gov_official_domain(self):
        s = analyse_sender("PMJAY <noreply@pmjay.gov.in>")
        assert s.is_official is True

    def test_empty_from_header(self):
        s = analyse_sender("")
        assert isinstance(s, SenderAnalysis)
        assert s.domain == "" or s.address == ""

    def test_bare_email_no_display_name(self):
        s = analyse_sender("user@example.com")
        assert s.address == "user@example.com"
        assert s.domain == "example.com"

    def test_notes_generated_for_spoofed_sender(self):
        s = analyse_sender('"Apollo Hospitals" <noreply@apoll0-helpdesk.top>')
        assert len(s.notes) > 0


# ══════════════════════════════════════════════════════════════════════════════
# 4. Keyword detection
# ══════════════════════════════════════════════════════════════════════════════

class TestDetectKeywords:
    def test_health_keywords_found(self):
        from healthphish.keywords import HEALTH_KEYWORDS
        text = "Your hospital appointment is confirmed. Contact the clinic doctor."
        found = detect_keywords(text, HEALTH_KEYWORDS)
        assert "hospital" in found
        assert "clinic" in found

    def test_urgency_keywords_found(self):
        from healthphish.keywords import URGENCY_KEYWORDS
        text = "URGENT: Verify your account or it will expire. Free reward claim!"
        found = detect_keywords(text, URGENCY_KEYWORDS)
        assert "urgent" in found or "verify" in found or "expire" in found

    def test_sensitive_keywords_found(self):
        from healthphish.keywords import SENSITIVE_KEYWORDS
        text = "Enter your OTP and Aadhaar card number to proceed with the payment."
        found = detect_keywords(text, SENSITIVE_KEYWORDS)
        assert "otp" in found or "aadhaar" in found or "payment" in found

    def test_no_false_positives_on_clean_text(self):
        from healthphish.keywords import URGENCY_KEYWORDS
        text = "Thank you for booking your appointment. See you tomorrow."
        found = detect_keywords(text, URGENCY_KEYWORDS)
        # "verify" and similar should not appear in this clean text
        assert not any(kw in found for kw in ["urgent", "suspend", "blocked"])

    def test_empty_text_returns_empty(self):
        from healthphish.keywords import HEALTH_KEYWORDS
        assert detect_keywords("", HEALTH_KEYWORDS) == []

    def test_returns_sorted_unique(self):
        from healthphish.keywords import URGENCY_KEYWORDS
        text = "verify verify verify claim claim"
        found = detect_keywords(text, URGENCY_KEYWORDS)
        assert found == sorted(set(found))


# ══════════════════════════════════════════════════════════════════════════════
# 5. URL assessment
# ══════════════════════════════════════════════════════════════════════════════

class TestAssessUrls:
    def test_empty_list(self, explainer):
        results = assess_urls([], explainer)
        assert results == []

    def test_single_official_url(self, explainer):
        results = assess_urls(["https://www.apollohospitals.com/doctors"], explainer)
        assert len(results) == 1
        assert results[0].risk_level == "Low"
        assert results[0].risk_score < 35

    def test_single_phishing_url(self, explainer):
        results = assess_urls(["http://apoll0hospitals.com/login"], explainer)
        assert len(results) == 1
        assert results[0].risk_level == "High"
        assert results[0].risk_score > 65

    def test_multiple_urls(self, explainer):
        urls = [
            "https://www.apollohospitals.com/",
            "http://apoll0hospitals.com/login",
            "http://103.45.12.88:8080/starhealth",
        ]
        results = assess_urls(urls, explainer)
        assert len(results) == 3
        levels = {r.risk_level for r in results}
        assert "High" in levels and "Low" in levels

    def test_result_fields_populated(self, explainer):
        results = assess_urls(["http://apoll0hospitals.com/login"], explainer)
        r = results[0]
        assert 0 <= r.risk_score <= 100
        assert r.risk_level in {"Low", "Medium", "High"}
        assert 0.0 <= r.probability <= 1.0
        assert r.registered_domain
        assert isinstance(r.red_flags, list)
        assert isinstance(r.green_flags, list)


# ══════════════════════════════════════════════════════════════════════════════
# 6. Score aggregation
# ══════════════════════════════════════════════════════════════════════════════

class TestAggregateScore:
    def _make_url_result(self, prob: float, level: str):
        from healthphish.email_analyzer import UrlResult
        return UrlResult(
            url="http://test.com/", risk_score=prob*100, risk_level=level,
            probability=prob, verdict="test", red_flags=[], green_flags=[],
            registered_domain="test.com",
        )

    def _make_sender(self, is_official=False, sim=0, suspicious_tld=False,
                     display_spoof=False, domain_spoof=False):
        return SenderAnalysis(
            raw="", display_name="", address="", local="",
            domain="test.com" if not is_official else "apollohospitals.com",
            is_official=is_official, brand_sim=sim, brand_edit=10, closest_brand="",
            suspicious_tld=suspicious_tld,
            display_name_spoofs_brand=display_spoof,
            domain_spoofs_brand=domain_spoof,
        )

    def test_no_signals_gives_low_score(self):
        sender = self._make_sender(is_official=True)
        score = _aggregate_score(sender, [], [], [], [])
        assert score < 35

    def test_high_risk_url_dominates(self):
        sender = self._make_sender(is_official=True)
        urls = [self._make_url_result(0.98, "High")]
        score = _aggregate_score(sender, urls, [], [], [])
        assert score > 40   # 0.50 × 98 = 49

    def test_urgency_keywords_raise_score(self):
        sender = self._make_sender(is_official=True)
        score = _aggregate_score(sender, [], [], ["urgent", "verify", "claim", "expire"], [])
        assert score > 10

    def test_spoofed_sender_raises_score(self):
        sender = self._make_sender(
            is_official=False, sim=92, suspicious_tld=True,
            display_spoof=True, domain_spoof=True
        )
        score = _aggregate_score(sender, [], [], [], [])
        assert score > 15

    def test_score_capped_at_100(self):
        sender = self._make_sender(is_official=False, sim=99, suspicious_tld=True,
                                   display_spoof=True, domain_spoof=True)
        urls = [self._make_url_result(0.99, "High")] * 5
        urgency = ["urgent", "verify", "claim", "expire", "free", "reward"]
        sensitive = ["otp", "aadhaar", "kyc", "login", "password"]
        score = _aggregate_score(sender, urls, [], urgency, sensitive)
        assert 0 <= score <= 100

    def test_overall_level_thresholds(self):
        assert _overall_level(10)  == "Low"
        assert _overall_level(50)  == "Medium"
        assert _overall_level(90)  == "High"
        assert _overall_level(35)  == "Medium"   # boundary
        assert _overall_level(65)  == "High"     # boundary


# ══════════════════════════════════════════════════════════════════════════════
# 7. Full pipeline — analyse_email
# ══════════════════════════════════════════════════════════════════════════════

class TestAnalyseEmail:
    def test_phishing_email_high_risk(self, explainer):
        report = analyse_email(PHISHING_EMAIL_TEXT, explainer, is_eml=False)
        assert isinstance(report, EmailRiskReport)
        assert report.overall_level in {"Medium", "High"}
        assert report.overall_score > 30

    def test_legit_email_low_risk(self, explainer):
        report = analyse_email(LEGIT_EMAIL_TEXT, explainer, is_eml=False)
        assert report.overall_level == "Low"
        assert report.overall_score < 35

    def test_html_email_bytes(self, explainer):
        report = analyse_email(HTML_EMAIL_BYTES, explainer, is_eml=True)
        assert isinstance(report, EmailRiskReport)
        assert len(report.url_results) >= 1

    def test_body_only_no_headers(self, explainer):
        report = analyse_email(BODY_ONLY_TEXT, explainer, is_eml=False)
        assert isinstance(report, EmailRiskReport)
        assert len(report.url_results) >= 1

    def test_empty_input(self, explainer):
        report = analyse_email("", explainer, is_eml=False)
        assert isinstance(report, EmailRiskReport)
        assert report.url_results == []

    def test_indicators_not_empty_for_phishing(self, explainer):
        report = analyse_email(PHISHING_EMAIL_TEXT, explainer, is_eml=False)
        assert len(report.indicators) > 0

    def test_phishing_email_urgency_keywords_found(self, explainer):
        report = analyse_email(PHISHING_EMAIL_TEXT, explainer, is_eml=False)
        assert len(report.urgency_keywords) > 0

    def test_phishing_email_sensitive_keywords_found(self, explainer):
        report = analyse_email(PHISHING_EMAIL_TEXT, explainer, is_eml=False)
        assert len(report.sensitive_keywords) > 0

    def test_phishing_email_health_keywords_found(self, explainer):
        report = analyse_email(PHISHING_EMAIL_TEXT, explainer, is_eml=False)
        assert len(report.health_keywords) > 0

    def test_phishing_sender_not_official(self, explainer):
        report = analyse_email(PHISHING_EMAIL_TEXT, explainer, is_eml=False)
        assert report.sender.is_official is False

    def test_legit_sender_is_official(self, explainer):
        report = analyse_email(LEGIT_EMAIL_TEXT, explainer, is_eml=False)
        assert report.sender.is_official is True

    def test_phishing_urls_scored_high(self, explainer):
        report = analyse_email(PHISHING_EMAIL_TEXT, explainer, is_eml=False)
        high_urls = [r for r in report.url_results if r.risk_level == "High"]
        assert len(high_urls) >= 1

    def test_report_has_all_fields(self, explainer):
        report = analyse_email(PHISHING_EMAIL_TEXT, explainer, is_eml=False)
        assert isinstance(report.parsed, ParsedEmail)
        assert isinstance(report.sender, SenderAnalysis)
        assert isinstance(report.health_keywords, list)
        assert isinstance(report.urgency_keywords, list)
        assert isinstance(report.sensitive_keywords, list)
        assert isinstance(report.url_results, list)
        assert 0 <= report.overall_score <= 100
        assert report.overall_level in {"Low", "Medium", "High"}
        assert report.overall_verdict
        assert isinstance(report.indicators, list)

    def test_no_crash_on_garbage_bytes(self, explainer):
        report = analyse_email(b"\x00\x01\x02garbage", explainer, is_eml=True)
        assert isinstance(report, EmailRiskReport)

    def test_no_crash_on_missing_from_header(self, explainer):
        email_no_from = "Subject: Test\n\nHello world http://evil.top/x"
        report = analyse_email(email_no_from, explainer, is_eml=False)
        assert isinstance(report, EmailRiskReport)


# ══════════════════════════════════════════════════════════════════════════════
# 8. Edge cases
# ══════════════════════════════════════════════════════════════════════════════

class TestEdgeCases:
    def test_email_with_no_urls(self, explainer):
        text = "From: a@b.com\nSubject: Hi\n\nJust a plain message with no links."
        report = analyse_email(text, explainer)
        assert report.url_results == []
        assert any("No URLs" in ind for ind in report.indicators)

    def test_email_with_many_urls(self, explainer):
        urls_block = "\n".join(f"http://evil{i}.top/path" for i in range(20))
        text = f"From: x@evil.top\nSubject: Test\n\n{urls_block}"
        report = analyse_email(text, explainer)
        assert len(report.url_results) == 20

    def test_url_with_unicode_in_email(self, explainer):
        text = "From: x@b.com\nSubject: Test\n\nVisit https://аpollohospitals.com/login"
        report = analyse_email(text, explainer)
        assert len(report.url_results) >= 1

    def test_sender_with_display_name_only(self, explainer):
        text = "From: Apollo Hospitals\nSubject: Hi\n\nHello"
        report = analyse_email(text, explainer)
        assert isinstance(report.sender, SenderAnalysis)

    def test_multipart_email(self, explainer):
        raw = textwrap.dedent("""\
            From: phisher@evil.top
            Subject: Test
            MIME-Version: 1.0
            Content-Type: multipart/alternative; boundary="boundary"

            --boundary
            Content-Type: text/plain; charset=utf-8

            Plain text: http://evil.top/plain

            --boundary
            Content-Type: text/html; charset=utf-8

            <a href="http://evil.top/html">HTML link</a>

            --boundary--
        """)
        report = analyse_email(raw, explainer)
        url_strs = [r.url for r in report.url_results]
        assert any("evil.top/plain" in u for u in url_strs)
        assert any("evil.top/html" in u for u in url_strs)
