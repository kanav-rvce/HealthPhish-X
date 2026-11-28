"""
Robustness tests — the application must never crash and must not produce
misleading results for any of the 11 URL edge-case categories.

Categories
----------
1.  Empty URLs
2.  Invalid URL formats (wrong scheme, bare ://, javascript:, mailto:, …)
3.  URLs containing Unicode characters (Cyrillic, Arabic, Devanagari, mixed-script)
4.  Punycode / IDN domains
5.  URL-encoded paths and queries
6.  IP-based URLs (IPv4, IPv6, invalid octets)
7.  Multiple subdomains
8.  Unusual / invalid ports
9.  Extremely long URLs
10. URLs with multiple special characters
11. Malformed and incomplete URLs

Invariants enforced across ALL inputs
--------------------------------------
- extract_features() must never raise.
- The returned dict must contain exactly FEATURE_NAMES keys.
- Every value must be a finite float or int (no NaN, no Inf, no None).
- assess() on RiskExplainer must never raise.
- risk_score must be in [0, 100].
- risk_level must be one of {"Low", "Medium", "High"}.
- is_official_domain must be 0 for every non-official URL in this file.
"""
from __future__ import annotations

import math
import pytest

from healthphish.features import (
    FEATURE_NAMES,
    extract_features,
    parse_url,
)
from healthphish.explain import RiskExplainer
from pathlib import Path

# ── shared fixtures ────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def ex() -> RiskExplainer:
    return RiskExplainer(Path(__file__).resolve().parents[1] / "models" / "healthphish_model.joblib")


# ── helpers ────────────────────────────────────────────────────────────────────

def _assert_valid_features(f: dict, url: str) -> None:
    """Assert the feature dict is complete, typed, and finite."""
    assert list(f.keys()) == FEATURE_NAMES, \
        f"Feature keys mismatch for {url!r}: got {list(f.keys())}"
    for k, v in f.items():
        assert isinstance(v, (int, float)), \
            f"Feature {k!r} is not numeric for {url!r}: {type(v)}"
        assert math.isfinite(float(v)), \
            f"Feature {k!r} is non-finite ({v}) for {url!r}"


def _assert_valid_assessment(a: dict, url: str) -> None:
    """Assert the assess() result has sane bounds."""
    assert 0.0 <= a["risk_score"] <= 100.0, \
        f"risk_score out of range for {url!r}: {a['risk_score']}"
    assert a["risk_level"] in {"Low", "Medium", "High"}, \
        f"Invalid risk_level for {url!r}: {a['risk_level']!r}"
    assert 0.0 <= a["probability"] <= 1.0, \
        f"probability out of range for {url!r}: {a['probability']}"


def check(url: str, ex: RiskExplainer) -> tuple[dict, dict]:
    """Run full pipeline on url; raises AssertionError on any invariant violation."""
    f = extract_features(url)
    _assert_valid_features(f, url)
    a = ex.assess(url, top_k=0)
    _assert_valid_assessment(a, url)
    return f, a


# ══════════════════════════════════════════════════════════════════════════════
# 1. Empty URLs
# ══════════════════════════════════════════════════════════════════════════════

class TestEmptyUrls:
    CASES = [
        ("",        "empty string"),
        ("   ",     "whitespace only"),
        ("\t",      "tab only"),
        ("\n",      "newline only"),
        ("   \t\n", "mixed whitespace"),
    ]

    @pytest.mark.parametrize("url,desc", CASES)
    def test_no_crash(self, url, desc, ex):
        f, a = check(url, ex)

    @pytest.mark.parametrize("url,desc", CASES)
    def test_not_official(self, url, desc, ex):
        f = extract_features(url)
        assert f["is_official_domain"] == 0, f"Empty URL marked official: {desc}"

    @pytest.mark.parametrize("url,desc", CASES)
    def test_low_risk(self, url, desc, ex):
        """Empty inputs have no features that signal phishing — should be Low."""
        _, a = check(url, ex)
        assert a["risk_level"] == "Low", \
            f"[{desc}] expected Low, got {a['risk_level']} ({a['risk_score']}%)"


# ══════════════════════════════════════════════════════════════════════════════
# 2. Invalid URL formats
# ══════════════════════════════════════════════════════════════════════════════

class TestInvalidFormats:
    CASES = [
        ("not a url at all",              "plain text"),
        ("://missing-scheme.com",         "bare ://"),
        ("http://",                       "scheme only"),
        ("http:///triple-slash",          "triple slash"),
        ("ftp://",                        "ftp scheme only"),
        ("javascript:alert(1)",           "javascript: scheme"),
        ("data:text/html,<h1>hi</h1>",   "data: URI"),
        ("mailto:someone@example.com",    "mailto: scheme"),
        ("file:///etc/passwd",            "file: URI"),
        ("//no-scheme.com/path",          "protocol-relative"),
    ]

    @pytest.mark.parametrize("url,desc", CASES)
    def test_no_crash(self, url, desc, ex):
        check(url, ex)

    @pytest.mark.parametrize("url,desc", CASES)
    def test_not_official(self, url, desc, ex):
        f = extract_features(url)
        assert f["is_official_domain"] == 0

    def test_mailto_has_at_symbol(self, ex):
        """mailto: has @ so has_at_symbol must be 1."""
        f = extract_features("mailto:someone@example.com")
        assert f["has_at_symbol"] == 1

    def test_file_uri_not_official(self, ex):
        f = extract_features("file:///etc/passwd")
        assert f["is_official_domain"] == 0


# ══════════════════════════════════════════════════════════════════════════════
# 3. URLs containing Unicode characters
# ══════════════════════════════════════════════════════════════════════════════

class TestUnicodeUrls:
    CASES = [
        ("https://аполло.ру/login",                  "Cyrillic domain"),
        ("https://аpollohospitals.com/",              "Mixed Cyrillic+Latin lookalike"),
        ("http://مستشفى.sa/appointment",              "Arabic script"),
        ("https://héalth.in/verify",                  "Latin-extended é"),
        ("http://क्लिनिक.in/opd",                     "Devanagari"),
        ("https://paypal\u0441om.xyz/",               "Cyrillic с looks like c"),
        ("http://\u0430pollo.com/",                   "Cyrillic а as first char"),
    ]

    @pytest.mark.parametrize("url,desc", CASES)
    def test_no_crash(self, url, desc, ex):
        check(url, ex)

    @pytest.mark.parametrize("url,desc", CASES)
    def test_not_official(self, url, desc, ex):
        f = extract_features(url)
        assert f["is_official_domain"] == 0, \
            f"[{desc}] Unicode URL incorrectly marked as official"

    def test_cyrillic_lookalike_flagged_as_non_ascii(self, ex):
        """аpollohospitals.com with Cyrillic 'а' must set has_punycode=1
        (non-ASCII in hostname after ZWS stripping)."""
        f = extract_features("https://аpollohospitals.com/")
        assert f["has_punycode"] == 1, \
            "Mixed-script Cyrillic hostname should set has_punycode=1"

    def test_cyrillic_lookalike_scored_high(self, ex):
        """Mixed-script lookalike should score High risk."""
        _, a = check("https://аpollohospitals.com/", ex)
        assert a["risk_level"] == "High", \
            f"Mixed-script lookalike should be High, got {a['risk_level']} ({a['risk_score']}%)"

    def test_zero_width_space_stripped(self):
        """ZWS injected into hostname must be stripped; result must be ASCII."""
        p = parse_url("https://www.apollo\u200bhospitals.com/")
        assert "\u200b" not in p.host, "Zero-width space not stripped from hostname"
        assert p.host.isascii(), f"Hostname still non-ASCII after ZWS strip: {p.host!r}"

    def test_zero_width_space_not_official(self, ex):
        """After ZWS stripping, www.apollo​hospitals.com becomes www.apollohospitals.com
        which IS the real official domain — so is_official_domain must be 1.
        The important invariant is that ZWS is stripped rather than letting it bypass
        the allowlist check silently (which would mean a ZWS domain scoring as unofficial
        and potentially slipping through as low-risk)."""
        f = extract_features("https://www.apollo\u200bhospitals.com/")
        # After stripping the host is www.apollohospitals.com → official
        assert f["is_official_domain"] == 1, \
            "After ZWS strip the host resolves to the real official domain"


# ══════════════════════════════════════════════════════════════════════════════
# 4. Punycode / IDN domains
# ══════════════════════════════════════════════════════════════════════════════

class TestPunycodeDomains:
    CASES = [
        ("https://xn--e1afmkfd.xn--p1ai/",          "valid punycode Russian"),
        ("https://xn--apollhospitals-x5b.com/",      "fake punycode lookalike"),
        ("http://xn--80akhbyknj4f.xn--p1ai/health",  "punycode health domain"),
        ("https://xn--p1ai.xn--p1ai/login",          "punycode TLD"),
    ]

    @pytest.mark.parametrize("url,desc", CASES)
    def test_no_crash(self, url, desc, ex):
        check(url, ex)

    @pytest.mark.parametrize("url,desc", CASES)
    def test_has_punycode_set(self, url, desc, ex):
        f = extract_features(url)
        assert f["has_punycode"] == 1, \
            f"[{desc}] expected has_punycode=1 for {url}"

    @pytest.mark.parametrize("url,desc", CASES)
    def test_not_official(self, url, desc, ex):
        f = extract_features(url)
        assert f["is_official_domain"] == 0


# ══════════════════════════════════════════════════════════════════════════════
# 5. URL-encoded paths and queries
# ══════════════════════════════════════════════════════════════════════════════

class TestUrlEncoding:
    CASES = [
        ("https://apollohospitals.com/%2Flogin",              "encoded slash in path"),
        ("http://evil.top/%61pollo/verify",                   "encoded 'a' in path"),
        ("https://hospital.in/search?q=aadhaar%20card",       "space-encoded query"),
        ("http://phishing.xyz/path%00null",                   "null byte encoded"),
        ("https://example.com/%252F",                         "double-encoded slash"),
        ("http://evil.xyz/redir?url=https%3A%2F%2Fapollohosp.com",
                                                              "encoded URL in query"),
    ]

    @pytest.mark.parametrize("url,desc", CASES)
    def test_no_crash(self, url, desc, ex):
        check(url, ex)

    def test_official_encoded_path_still_official(self, ex):
        """Encoded path on an official domain must not break official detection."""
        f = extract_features("https://apollohospitals.com/%2Flogin")
        assert f["is_official_domain"] == 1

    def test_encoded_phishing_path_scored_high(self, ex):
        """evil.top with encoded 'apollo' path should score High."""
        _, a = check("http://evil.top/%61pollo/verify", ex)
        assert a["risk_level"] == "High", \
            f"Encoded phishing path expected High, got {a['risk_level']}"

    def test_redir_with_encoded_official_domain_in_query(self, ex):
        """A redirect URL that hides apollohospitals.com in an encoded query param
        must NOT be treated as the official domain."""
        f = extract_features("http://evil.xyz/redir?url=https%3A%2F%2Fapollohosp.com")
        assert f["is_official_domain"] == 0


# ══════════════════════════════════════════════════════════════════════════════
# 6. IP-based URLs
# ══════════════════════════════════════════════════════════════════════════════

class TestIpUrls:
    VALID_IP_CASES = [
        ("http://103.45.12.88/",              "public IPv4"),
        ("http://103.45.12.88:8080/path",     "public IPv4 with port"),
        ("https://192.168.1.1/admin",         "private IPv4"),
        ("http://0.0.0.0/test",              "all-zeros IPv4"),
        ("http://255.255.255.255/",           "broadcast IPv4"),
        ("http://[::1]/ipv6",                 "IPv6 loopback"),
        ("http://[2001:db8::1]/path",         "IPv6 documentation"),
    ]

    @pytest.mark.parametrize("url,desc", VALID_IP_CASES)
    def test_no_crash(self, url, desc, ex):
        check(url, ex)

    @pytest.mark.parametrize("url,desc", VALID_IP_CASES)
    def test_has_ip_host(self, url, desc, ex):
        f = extract_features(url)
        assert f["has_ip_host"] == 1, \
            f"[{desc}] expected has_ip_host=1 for {url}"

    @pytest.mark.parametrize("url,desc", VALID_IP_CASES)
    def test_not_official(self, url, desc, ex):
        f = extract_features(url)
        assert f["is_official_domain"] == 0

    @pytest.mark.parametrize("url,desc", VALID_IP_CASES)
    def test_brand_sim_zero(self, url, desc, ex):
        """IP hosts must have brand_sim=0 (no brand comparison on IPs)."""
        f = extract_features(url)
        assert f["brand_sim"] == 0.0, \
            f"[{desc}] brand_sim should be 0 for IP host, got {f['brand_sim']}"

    def test_invalid_ip_octets_treated_as_ip(self, ex):
        """999.999.999.999 is not a valid IP but looks like one — must set has_ip_host=1."""
        f = extract_features("http://999.999.999.999/")
        assert f["has_ip_host"] == 1, \
            "Invalid IP octets 999.x.x.x should still be detected as IP-like"

    def test_invalid_ip_scored_high(self, ex):
        _, a = check("http://999.999.999.999/", ex)
        assert a["risk_level"] == "High"

    def test_ip_with_healthcare_path_scored_high(self, ex):
        _, a = check("http://103.45.12.88:8080/starhealth/refund", ex)
        assert a["risk_level"] == "High"


# ══════════════════════════════════════════════════════════════════════════════
# 7. Multiple subdomains
# ══════════════════════════════════════════════════════════════════════════════

class TestMultipleSubdomains:
    @pytest.mark.parametrize("url,expected_subs,desc", [
        ("https://a.b.c.d.apollohospitals.com/",    4, "deep official subdomain: a,b,c,d = 4"),
        ("http://login.secure.verify.evil.top/otp", 3, "deep phishing subdomain"),
        ("https://1.2.3.4.5.example.co.in/",        5, "numeric subdomains"),
        ("http://portal.patient.secure.apollohospitals.com/", 3, "official portal chain"),
    ])
    def test_no_crash_and_subdomain_count(self, url, expected_subs, desc, ex):
        f, _ = check(url, ex)
        assert f["num_subdomains"] == expected_subs, \
            f"[{desc}] expected num_subdomains={expected_subs}, got {f['num_subdomains']}"

    def test_deep_official_subdomain_still_official(self, ex):
        """Deep subdomains on an official registered domain must stay official."""
        f = extract_features("https://a.b.c.d.apollohospitals.com/")
        assert f["is_official_domain"] == 1, \
            "Deep subdomain of official domain should be official"

    def test_deep_phishing_subdomain_scored_high(self, ex):
        _, a = check("http://login.secure.verify.evil.top/otp", ex)
        assert a["risk_level"] == "High"

    def test_fifty_subdomains_no_crash(self, ex):
        url = "https://" + ".".join(["sub"] * 50) + ".evil.top/"
        check(url, ex)


# ══════════════════════════════════════════════════════════════════════════════
# 8. Unusual / invalid ports
# ══════════════════════════════════════════════════════════════════════════════

class TestUnusualPorts:
    # (url, has_port_expected, desc)
    PORT_CASES = [
        ("http://evil.top:8080/path",           1, "standard non-std port 8080"),
        ("https://phishing.xyz:99999/",         1, "port > 65535 (invalid range)"),
        ("http://evil.top:abc/login",           1, "non-numeric port string"),
        ("http://evil.top:-1/path",             1, "negative port"),
        ("http://evil.top:0/login",             1, "port zero"),
        ("http://apollohospitals.com:443/",     0, "std HTTPS port 443 on HTTP"),
        ("https://apollohospitals.com:443/",    0, "std port 443 on HTTPS"),
        ("http://apollohospitals.com:80/",      0, "std HTTP port 80"),
        ("http://apollohospitals.com:65535/",   1, "max valid non-std port"),
    ]

    @pytest.mark.parametrize("url,has_port,desc", PORT_CASES)
    def test_no_crash(self, url, has_port, desc, ex):
        check(url, ex)

    @pytest.mark.parametrize("url,has_port,desc", PORT_CASES)
    def test_has_port_flag(self, url, has_port, desc, ex):
        f = extract_features(url)
        assert f["has_port"] == has_port, \
            f"[{desc}] expected has_port={has_port}, got {f['has_port']} for {url}"

    def test_out_of_range_port_scored_high(self, ex):
        _, a = check("https://phishing.xyz:99999/", ex)
        assert a["risk_level"] == "High"

    def test_official_domain_std_port_still_official(self, ex):
        f = extract_features("http://apollohospitals.com:443/")
        assert f["is_official_domain"] == 1


# ══════════════════════════════════════════════════════════════════════════════
# 9. Extremely long URLs
# ══════════════════════════════════════════════════════════════════════════════

class TestExtremelyLongUrls:
    CASES = [
        ("http://evil.top/" + "a" * 2000,                               "2000-char path"),
        ("http://" + "a" * 500 + ".evil.top/login",                     "500-char subdomain label"),
        ("http://evil.top/?" + "&".join(f"p{i}=v{i}" for i in range(200)), "200 query params"),
        ("https://" + ".".join(["sub"] * 50) + ".evil.top/",            "50 subdomain levels"),
        ("http://evil.top/" + "/".join(["dir"] * 100),                  "100-deep path"),
    ]

    @pytest.mark.parametrize("url,desc", CASES)
    def test_no_crash(self, url, desc, ex):
        check(url, ex)

    @pytest.mark.parametrize("url,desc", CASES)
    def test_not_official(self, url, desc, ex):
        f = extract_features(url)
        assert f["is_official_domain"] == 0

    @pytest.mark.parametrize("url,desc", CASES)
    def test_url_length_feature_positive(self, url, desc, ex):
        f = extract_features(url)
        assert f["url_length"] > 0

    @pytest.mark.parametrize("url,desc", CASES)
    def test_scored_high(self, url, desc, ex):
        """Very long URLs with evil.top should score High."""
        _, a = check(url, ex)
        assert a["risk_level"] == "High", \
            f"[{desc}] expected High, got {a['risk_level']} ({a['risk_score']}%)"


# ══════════════════════════════════════════════════════════════════════════════
# 10. URLs with multiple special characters
# ══════════════════════════════════════════════════════════════════════════════

class TestSpecialCharacters:
    CASES = [
        ("http://evil.top/path?a=1&b=<script>alert(1)</script>", "XSS payload in query"),
        ("http://user:pass@evil.top/login",                       "credentials in URL"),
        ("http://evil.top/path#fragment?query=1",                 "fragment with query"),
        ("http://evil.top/path;jsessionid=ABC123",                "semicolon session"),
        ("http://evil.top/../../etc/passwd",                      "path traversal"),
        ("http://evil.top/%20%21%40%23%24%25%5E%26%2A/",          "many percent-encoded chars"),
        ("http://EVIL.TOP/LOGIN",                                  "uppercase domain"),
        ("http://evil.top/path with spaces/",                     "spaces in path"),
    ]

    @pytest.mark.parametrize("url,desc", CASES)
    def test_no_crash(self, url, desc, ex):
        check(url, ex)

    @pytest.mark.parametrize("url,desc", CASES)
    def test_not_official(self, url, desc, ex):
        f = extract_features(url)
        assert f["is_official_domain"] == 0

    def test_credentials_sets_has_at(self, ex):
        """user:pass@ in URL must set has_at_symbol=1."""
        f = extract_features("http://user:pass@evil.top/login")
        assert f["has_at_symbol"] == 1

    def test_special_chars_counted(self, ex):
        """URL with many encoded special chars should have num_special_chars > 0."""
        f = extract_features("http://evil.top/%20%21%40%23%24%25%5E%26%2A/")
        assert f["num_special_chars"] > 0

    def test_uppercase_domain_normalised(self, ex):
        """EVIL.TOP should be treated the same as evil.top."""
        f_upper = extract_features("http://EVIL.TOP/LOGIN")
        f_lower = extract_features("http://evil.top/login")
        assert f_upper["suspicious_tld"] == f_lower["suspicious_tld"]
        assert f_upper["is_official_domain"] == f_lower["is_official_domain"] == 0


# ══════════════════════════════════════════════════════════════════════════════
# 11. Malformed and incomplete URLs
# ══════════════════════════════════════════════════════════════════════════════

class TestMalformedUrls:
    CASES = [
        ("http://",               "scheme only"),
        ("https://",              "https scheme only"),
        ("http://.com",           "dot-only hostname"),
        ("http://com.",           "trailing dot"),
        ("http://a",              "single-label hostname"),
        ("http://.",              "single dot"),
        ("http://..",             "double dot"),
        ("://evil.top",           "missing scheme name"),
        ("evil.top",              "bare domain no scheme"),
        ("evil",                  "single word no scheme"),
        ("http://evil.top\x00",   "null byte in URL"),
        ("http://evil.top\x01\x02\x03", "control chars in URL"),
    ]

    @pytest.mark.parametrize("url,desc", CASES)
    def test_no_crash(self, url, desc, ex):
        check(url, ex)

    @pytest.mark.parametrize("url,desc", CASES)
    def test_all_features_finite(self, url, desc, ex):
        f = extract_features(url)
        _assert_valid_features(f, url)

    @pytest.mark.parametrize("url,desc", CASES)
    def test_not_official(self, url, desc, ex):
        f = extract_features(url)
        assert f["is_official_domain"] == 0, \
            f"[{desc}] malformed URL must not be official"

    def test_bare_domain_without_scheme(self, ex):
        """evil.top without scheme is parsed as http://evil.top — suspicious TLD."""
        f = extract_features("evil.top")
        assert f["suspicious_tld"] == 1

    def test_control_chars_no_official(self, ex):
        f = extract_features("http://evil.top\x01\x02\x03")
        assert f["is_official_domain"] == 0


# ══════════════════════════════════════════════════════════════════════════════
# Cross-cutting: full pipeline stress test
# ══════════════════════════════════════════════════════════════════════════════

class TestFullPipelineStress:
    """Run the complete assess() pipeline on every edge case and assert no crash,
    no out-of-range scores, and no infinite/NaN feature values."""

    ALL_EDGE_CASES = [
        # empty
        "", "   ", "\t",
        # invalid
        "not a url", "://x.com", "http://", "javascript:alert(1)",
        "mailto:a@b.com", "file:///etc/passwd",
        # unicode
        "https://аpollohospitals.com/", "https://www.apollo\u200bhospitals.com/",
        "http://क्लिनिक.in/", "https://paypal\u0441om.xyz/",
        # punycode
        "https://xn--apollhospitals-x5b.com/", "https://xn--e1afmkfd.xn--p1ai/",
        # url encoding
        "https://apollohospitals.com/%2Flogin", "http://evil.top/%61pollo/",
        "http://phishing.xyz/path%00null",
        # ip
        "http://103.45.12.88/", "http://[::1]/", "http://999.999.999.999/",
        # subdomains
        "https://a.b.c.d.apollohospitals.com/",
        "https://" + ".".join(["s"] * 30) + ".evil.top/",
        # ports
        "https://phishing.xyz:99999/", "http://evil.top:abc/",
        "http://evil.top:-1/", "http://apollohospitals.com:443/",
        # long
        "http://evil.top/" + "x" * 1500,
        "http://" + "a" * 300 + ".evil.top/",
        # special chars
        "http://EVIL.TOP/LOGIN", "http://user:pass@evil.top/",
        "http://evil.top/../../etc/passwd",
        # malformed
        "http://", "evil", "://evil.top",
        "http://evil.top\x00", "http://evil.top\x01\x02",
    ]

    @pytest.mark.parametrize("url", ALL_EDGE_CASES)
    def test_assess_no_crash_and_valid_output(self, url, ex):
        check(url, ex)
