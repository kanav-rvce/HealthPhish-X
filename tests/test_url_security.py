"""Tests for healthphish.url_security — Advanced URL Security Checks.

Covers all 11 check functions and the SecurityReport aggregate properties
across 10 URL categories:
  1. Normal legitimate healthcare URLs
  2. Typosquatted healthcare domains
  3. Unicode and homoglyph domains
  4. Punycode URLs
  5. Excessively encoded URLs
  6. IP-based URLs
  7. URLs with unusual ports
  8. Misleading subdomains
  9. Long and malformed URLs
  10. URLs containing suspicious special characters
"""
from __future__ import annotations

import pytest

from healthphish.url_security import (
    HIGH, INFO, LOW, MEDIUM,
    CheckResult,
    SecurityReport,
    check_brand_in_path_query,
    check_ip_host,
    check_misleading_subdomain,
    check_nested_subdomains,
    check_punycode_idn,
    check_special_characters,
    check_suspicious_file_extension,
    check_suspicious_port,
    check_unicode_homoglyphs,
    check_url_encoding,
    check_url_structure_anomalies,
    run_security_checks,
)
from healthphish.features import parse_url


# ── helpers ────────────────────────────────────────────────────────────────────

def _p(url: str):
    return parse_url(url)


def _run(url: str) -> SecurityReport:
    return run_security_checks(url)


# ══════════════════════════════════════════════════════════════════════════════
# Invariants — every URL must produce a valid SecurityReport
# ══════════════════════════════════════════════════════════════════════════════

class TestInvariants:
    URLS = [
        "https://www.apollohospitals.com/doctors",
        "http://apoll0hospitals.com/login",
        "https://аpollohospitals.com/",
        "https://xn--apollhospitals-x5b.com/",
        "http://evil.top/%61pollo%2Flogin?otp=%00null",
        "http://103.45.12.88:8080/starhealth/refund",
        "http://evil.top:99999/path",
        "http://apollohospitals.com.verify-login.top/otp",
        "http://evil.top/" + "a" * 600,
        "http://www.hdfcergo.com@secure-update.xyz/login",
        "",
        "not a url",
        "http://",
    ]

    @pytest.mark.parametrize("url", URLS)
    def test_no_crash(self, url):
        r = _run(url)
        assert isinstance(r, SecurityReport)

    @pytest.mark.parametrize("url", URLS)
    def test_exactly_11_checks(self, url):
        r = _run(url)
        assert r.total_checks == 11

    @pytest.mark.parametrize("url", URLS)
    def test_all_check_results_valid(self, url):
        r = _run(url)
        valid_severities = {HIGH, MEDIUM, LOW, INFO}
        for c in r.checks:
            assert isinstance(c, CheckResult)
            assert isinstance(c.detected, bool)
            assert c.severity in valid_severities
            assert isinstance(c.explanation, str) and c.explanation
            assert isinstance(c.evidence, str)
            assert isinstance(c.check_id, str) and c.check_id

    @pytest.mark.parametrize("url", URLS)
    def test_report_properties_consistent(self, url):
        r = _run(url)
        assert r.n_detected == len(r.detected_checks)
        counts = r.counts_by_severity
        assert sum(counts.values()) == r.n_detected
        assert r.highest_severity in {HIGH, MEDIUM, LOW, INFO}
        assert isinstance(r.structural_assessment, str)
        assert 0 <= len(r.top_findings) <= 5


# ══════════════════════════════════════════════════════════════════════════════
# 1. Legitimate healthcare URLs — minimal false positives
# ══════════════════════════════════════════════════════════════════════════════

class TestLegitimateUrls:
    LEGIT = [
        "https://www.apollohospitals.com/doctors/cardiology",
        "https://pmjay.gov.in/beneficiary/search",
        "https://www.starhealth.in/health-insurance/plans",
        "https://1mg.com/medicines",
        "https://practo.com/consult-online",
        "https://cowin.gov.in/",
    ]

    @pytest.mark.parametrize("url", LEGIT)
    def test_no_high_severity_for_legit(self, url):
        r = _run(url)
        high_checks = [c for c in r.detected_checks if c.severity == HIGH]
        assert not high_checks, \
            f"False High-severity flag on legit URL {url}: " \
            f"{[(c.check_name, c.explanation[:60]) for c in high_checks]}"

    @pytest.mark.parametrize("url", LEGIT)
    def test_ip_host_not_flagged_for_legit(self, url):
        r = _run(url)
        ip_checks = [c for c in r.checks if c.check_id == "ip_host"]
        assert ip_checks[0].detected is False

    @pytest.mark.parametrize("url", LEGIT)
    def test_misleading_subdomain_not_flagged(self, url):
        r = _run(url)
        sub_checks = [c for c in r.checks if c.check_id == "misleading_subdomain"]
        assert sub_checks[0].detected is False


# ══════════════════════════════════════════════════════════════════════════════
# 2. Typosquatted healthcare domains
# ══════════════════════════════════════════════════════════════════════════════

class TestTyposquattedDomains:
    @pytest.mark.parametrize("url,desc", [
        ("http://apoll0hospitals.com/login",  "0→o homoglyph"),
        ("http://fort1shealthcare.com/",      "1→i homoglyph fortis"),
    ])
    def test_homoglyph_detected(self, url, desc):
        p = _p(url)
        c = check_unicode_homoglyphs(p)
        assert c.detected is True and c.severity == HIGH, \
            f"[{desc}] homoglyph not detected: {c.explanation}"

    @pytest.mark.parametrize("url,desc", [
        ("http://apoll0hospitals.com/login",  "0→o"),
        ("http://fort1shealthcare.com/",      "1→i"),
    ])
    def test_full_report_has_high_flag(self, url, desc):
        r = _run(url)
        assert r.highest_severity == HIGH, f"[{desc}] expected High, got {r.highest_severity}"


# ══════════════════════════════════════════════════════════════════════════════
# 3. Unicode and homoglyph domains
# ══════════════════════════════════════════════════════════════════════════════

class TestUnicodeHomoglyphDomains:
    def test_cyrillic_mixed_script(self):
        # аpollohospitals.com with Cyrillic а
        url = "https://\u0430pollohospitals.com/"
        p = _p(url)
        c = check_unicode_homoglyphs(p)
        assert c.detected is True
        assert c.severity == HIGH

    def test_cyrillic_full_domain(self):
        url = "https://\u0430\u043f\u043e\u043b\u043b\u043e.\u0440\u0443/"
        p = _p(url)
        c = check_unicode_homoglyphs(p)
        assert c.detected is True

    def test_devanagari_domain(self):
        url = "http://\u0915\u094d\u0932\u093f\u0928\u093f\u0915.in/"
        p = _p(url)
        c = check_unicode_homoglyphs(p)
        assert c.detected is True

    def test_punycode_also_flagged_on_unicode(self):
        url = "https://\u0430pollohospitals.com/"
        p = _p(url)
        c_idn = check_punycode_idn(p)
        # non-ASCII without xn-- → medium
        assert c_idn.detected is True

    def test_ascii_domain_no_unicode_flag(self):
        p = _p("https://www.apollohospitals.com/")
        c = check_unicode_homoglyphs(p)
        assert c.detected is False


# ══════════════════════════════════════════════════════════════════════════════
# 4. Punycode / IDN URLs
# ══════════════════════════════════════════════════════════════════════════════

class TestPunycodeDomains:
    def test_xn_label_detected(self):
        p = _p("https://xn--apollhospitals-x5b.com/")
        c = check_punycode_idn(p)
        assert c.detected is True
        assert c.severity in {HIGH, MEDIUM}

    def test_plain_ascii_not_flagged(self):
        p = _p("https://apollohospitals.com/")
        c = check_punycode_idn(p)
        assert c.detected is False

    def test_russian_punycode(self):
        p = _p("https://xn--e1afmkfd.xn--p1ai/")
        c = check_punycode_idn(p)
        assert c.detected is True

    def test_evidence_contains_host(self):
        p = _p("https://xn--apollhospitals-x5b.com/")
        c = check_punycode_idn(p)
        assert c.evidence


# ══════════════════════════════════════════════════════════════════════════════
# 5. Excessively encoded URLs
# ══════════════════════════════════════════════════════════════════════════════

class TestUrlEncoding:
    def test_null_byte_high(self):
        p = _p("http://evil.top/path%00null")
        c = check_url_encoding(p)
        assert c.detected is True and c.severity == HIGH

    def test_double_encoded_high(self):
        p = _p("https://example.com/%252Flogin")
        c = check_url_encoding(p)
        assert c.detected is True and c.severity == HIGH

    def test_excessive_encoding_medium(self):
        # build a URL with many %XX sequences
        url = "http://evil.top/" + "%61" * 30
        p = _p(url)
        c = check_url_encoding(p)
        assert c.detected is True
        assert c.severity in {HIGH, MEDIUM}

    def test_encoded_slash_low(self):
        p = _p("https://apollohospitals.com/%2Flogin")
        c = check_url_encoding(p)
        # encoded slash on official domain — should still be flagged structurally
        assert c.detected is True

    def test_clean_url_not_flagged(self):
        p = _p("https://www.apollohospitals.com/doctors/cardiology")
        c = check_url_encoding(p)
        assert c.detected is False

    def test_single_normal_encoding_info(self):
        p = _p("https://hospital.in/search?q=aadhaar%20card")
        c = check_url_encoding(p)
        # only 1 encoded seq, below threshold → INFO or low
        assert c.severity in {INFO, LOW}


# ══════════════════════════════════════════════════════════════════════════════
# 6. IP-based URLs
# ══════════════════════════════════════════════════════════════════════════════

class TestIpUrls:
    @pytest.mark.parametrize("url,desc", [
        ("http://103.45.12.88/",          "public IPv4"),
        ("http://103.45.12.88:8080/path", "IPv4 with port"),
        ("https://192.168.1.1/admin",     "private IPv4"),
        ("http://[::1]/ipv6",             "IPv6 loopback"),
        ("http://999.999.999.999/",       "invalid octets"),
    ])
    def test_ip_detected_high(self, url, desc):
        p = _p(url)
        c = check_ip_host(p)
        assert c.detected is True, f"[{desc}] IP not detected"
        assert c.severity == HIGH, f"[{desc}] expected High, got {c.severity}"

    def test_domain_not_flagged_as_ip(self):
        p = _p("https://www.apollohospitals.com/")
        c = check_ip_host(p)
        assert c.detected is False

    def test_evidence_contains_ip(self):
        p = _p("http://103.45.12.88/")
        c = check_ip_host(p)
        assert "103.45" in c.evidence


# ══════════════════════════════════════════════════════════════════════════════
# 7. Unusual ports
# ══════════════════════════════════════════════════════════════════════════════

class TestSuspiciousPorts:
    @pytest.mark.parametrize("url,expected_sev,desc", [
        ("http://evil.top:8080/path",   MEDIUM, "dev port 8080"),
        ("https://phishing.xyz:99999/", HIGH,   "out-of-range port"),
        ("http://evil.top:abc/login",   HIGH,   "non-numeric port"),
        ("http://evil.top:-1/path",     HIGH,   "negative port"),
        ("http://evil.top:0/login",     HIGH,   "port zero"),
        ("http://evil.top:3000/api",    MEDIUM, "dev port 3000"),
    ])
    def test_suspicious_port_detected(self, url, expected_sev, desc):
        p = _p(url)
        c = check_suspicious_port(p)
        assert c.detected is True, f"[{desc}] port not detected"
        assert c.severity == expected_sev, \
            f"[{desc}] expected {expected_sev}, got {c.severity}"

    @pytest.mark.parametrize("url,desc", [
        ("http://apollohospitals.com:80/",  "std port 80"),
        ("https://apollohospitals.com:443/","std port 443"),
        ("https://apollohospitals.com/",    "no port"),
    ])
    def test_standard_port_not_flagged(self, url, desc):
        p = _p(url)
        c = check_suspicious_port(p)
        assert c.detected is False, f"[{desc}] standard port incorrectly flagged"


# ══════════════════════════════════════════════════════════════════════════════
# 8. Misleading subdomains
# ══════════════════════════════════════════════════════════════════════════════

class TestMisleadingSubdomains:
    def test_official_domain_in_subdomain_high(self):
        p = _p("http://apollohospitals.com.verify-login.top/otp")
        c = check_misleading_subdomain(p)
        assert c.detected is True and c.severity == HIGH

    def test_brand_token_in_subdomain_high(self):
        p = _p("http://secure-login.practo.evil.top/")
        c = check_misleading_subdomain(p)
        assert c.detected is True and c.severity == HIGH

    def test_official_domain_no_flag(self):
        p = _p("https://patient.apollohospitals.com/portal")
        c = check_misleading_subdomain(p)
        assert c.detected is False, "Official subdomain incorrectly flagged"

    def test_www_only_no_flag(self):
        p = _p("https://www.apollohospitals.com/")
        c = check_misleading_subdomain(p)
        assert c.detected is False

    def test_nested_brand_subdomain(self):
        p = _p("http://apollohospitals.login.verify.evil.xyz/")
        c = check_misleading_subdomain(p)
        assert c.detected is True

    def test_five_levels_nested_high(self):
        p = _p("https://a.b.c.d.e.evil.top/")
        c = check_nested_subdomains(p)
        assert c.detected is True and c.severity == HIGH

    def test_three_levels_medium(self):
        p = _p("http://login.secure.verify.evil.top/otp")
        c = check_nested_subdomains(p)
        assert c.detected is True and c.severity == MEDIUM

    def test_normal_subdomain_not_flagged(self):
        p = _p("https://patient.apollohospitals.com/")
        c = check_nested_subdomains(p)
        assert c.detected is False


# ══════════════════════════════════════════════════════════════════════════════
# 9. Long and malformed URLs
# ══════════════════════════════════════════════════════════════════════════════

class TestLongMalformedUrls:
    def test_very_long_url_high(self):
        url = "http://evil.top/" + "a" * 1001
        p = _p(url)
        c = check_url_structure_anomalies(p)
        assert c.detected is True and c.severity == HIGH

    def test_moderately_long_url_flagged(self):
        url = "http://evil.top/" + "a" * 300
        p = _p(url)
        c = check_url_structure_anomalies(p)
        # 316 chars — above the 200 normal threshold, so detected with Low or above
        assert c.detected is True, \
            f"expected detected=True for 316-char URL, got {c.severity}"

    def test_above_threshold_url_low(self):
        url = "https://apollohospitals.com/" + "p/" * 7
        p = _p(url)
        c = check_url_structure_anomalies(p)
        # Either path depth or URL length triggers a finding
        assert c.detected is True

    def test_path_traversal_medium(self):
        p = _p("http://evil.top/../../etc/passwd")
        c = check_url_structure_anomalies(p)
        assert c.detected is True

    def test_normal_url_not_flagged(self):
        p = _p("https://apollohospitals.com/doctors/cardiology")
        c = check_url_structure_anomalies(p)
        assert c.detected is False

    def test_empty_url_no_crash(self):
        r = _run("")
        assert r.total_checks == 11

    def test_malformed_scheme_no_crash(self):
        r = _run("://evil.top")
        assert r.total_checks == 11

    def test_long_label_medium(self):
        long_label = "a" * 40
        url = f"http://{long_label}.evil.top/"
        p = _p(url)
        c = check_url_structure_anomalies(p)
        assert c.detected is True

    def test_deep_path_medium(self):
        url = "http://evil.top/" + "/".join(["dir"] * 8)
        p = _p(url)
        c = check_url_structure_anomalies(p)
        assert c.detected is True


# ══════════════════════════════════════════════════════════════════════════════
# 10. Suspicious special characters
# ══════════════════════════════════════════════════════════════════════════════

class TestSpecialCharacters:
    def test_at_symbol_high(self):
        p = _p("http://www.hdfcergo.com@secure-update.xyz/login")
        c = check_special_characters(p)
        assert c.detected is True and c.severity == HIGH

    def test_double_slash_in_path_medium(self):
        p = _p("http://evil.top/path//redirect")
        c = check_special_characters(p)
        assert c.detected is True and c.severity == MEDIUM

    def test_many_hyphens_low(self):
        p = _p("http://free-health-check-up-apply-now.top/")
        c = check_special_characters(p)
        assert c.detected is True

    def test_clean_url_no_special_flag(self):
        p = _p("https://www.apollohospitals.com/doctors")
        c = check_special_characters(p)
        assert c.detected is False


# ══════════════════════════════════════════════════════════════════════════════
# Check-specific targeted tests
# ══════════════════════════════════════════════════════════════════════════════

class TestBrandInPathQuery:
    def test_official_domain_in_path_high(self):
        p = _p("http://evil.top/apollohospitals.com/verify")
        c = check_brand_in_path_query(p)
        assert c.detected is True and c.severity == HIGH

    def test_brand_token_in_path_medium(self):
        p = _p("http://evil.top/practo/login")
        c = check_brand_in_path_query(p)
        assert c.detected is True and c.severity == MEDIUM

    def test_official_domain_no_flag(self):
        p = _p("https://apollohospitals.com/doctors/cardiology")
        c = check_brand_in_path_query(p)
        assert c.detected is False

    def test_no_brand_in_path_clean(self):
        p = _p("http://evil.top/generic/path")
        c = check_brand_in_path_query(p)
        assert c.detected is False


class TestSuspiciousFileExtension:
    @pytest.mark.parametrize("url,sev,desc", [
        ("http://evil.top/update.exe",      HIGH,   ".exe"),
        ("http://evil.top/login.php",       HIGH,   ".php"),
        ("http://evil.top/report.pdf",      MEDIUM, ".pdf"),
        ("http://evil.top/data.zip",        MEDIUM, ".zip"),
        ("http://evil.top/styles.css",      INFO,   ".css clean"),
        ("https://apollohospitals.com/api", INFO,   "no extension"),
    ])
    def test_file_extension_severity(self, url, sev, desc):
        p = _p(url)
        c = check_suspicious_file_extension(p)
        if sev == INFO:
            assert c.detected is False or c.severity == INFO, \
                f"[{desc}] expected not-detected or INFO, got detected={c.detected} sev={c.severity}"
        else:
            assert c.detected is True and c.severity == sev, \
                f"[{desc}] expected detected=True sev={sev}, got {c.detected}/{c.severity}"


# ══════════════════════════════════════════════════════════════════════════════
# SecurityReport aggregate properties
# ══════════════════════════════════════════════════════════════════════════════

class TestSecurityReportAggregates:
    def test_phishing_url_high_overall(self):
        r = _run("http://apoll0hospitals.com/login")
        assert r.highest_severity == HIGH

    def test_ip_url_high_overall(self):
        r = _run("http://103.45.12.88:8080/starhealth/refund")
        assert r.highest_severity == HIGH

    def test_legit_url_no_high(self):
        r = _run("https://www.apollohospitals.com/doctors/cardiology")
        assert r.highest_severity != HIGH

    def test_structural_assessment_is_string(self):
        r = _run("http://apoll0hospitals.com/login")
        assert isinstance(r.structural_assessment, str) and len(r.structural_assessment) > 10

    def test_top_findings_sorted_by_severity(self):
        r = _run("http://apoll0hospitals.com/login")
        from healthphish.url_security import SEVERITY_ORDER
        sevs = [SEVERITY_ORDER[c.severity] for c in r.top_findings]
        assert sevs == sorted(sevs, reverse=True), "top_findings not sorted by severity"

    def test_counts_by_severity_sum_to_n_detected(self):
        r = _run("http://103.45.12.88:8080/starhealth/refund")
        assert sum(r.counts_by_severity.values()) == r.n_detected

    def test_empty_url_report(self):
        r = _run("")
        assert r.n_detected == 0 or r.highest_severity == INFO
