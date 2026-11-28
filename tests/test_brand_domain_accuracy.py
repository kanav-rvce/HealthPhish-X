"""
Comprehensive tests for brand-similarity and domain-identity correctness.

Covers:
  - Known legitimate healthcare domains (exact + www + HTTP/HTTPS variants)
  - Sub-domain portals of official brands
  - @ obfuscation — must NOT be official
  - Brand name embedded in an unrelated domain
  - Official domain embedded in subdomain/path
  - Genuine typosquatting attacks — must still be caught
  - describe() text is not misleading on official domains
  - No false-positive brand flags on non-healthcare legitimate URLs
"""
import pytest
import pandas as pd

from healthphish.features import extract_features, parse_url, brand_similarity
from healthphish.explain import describe, indicators


# ── helpers ───────────────────────────────────────────────────────────────────

def feat(url: str) -> dict:
    return extract_features(url)


def _extra(url: str) -> dict:
    p = parse_url(url)
    f = extract_features(url)
    _, edit, closest = brand_similarity(p.label)
    return {
        "edit": edit,
        "closest_brand": closest,
        "is_official": bool(f.get("is_official_domain", 0)),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 1. Official domains — no false flags
# ══════════════════════════════════════════════════════════════════════════════

class TestOfficialDomains:
    """Every variant of a real official domain must be is_official_domain=1
    with zero brand-typo flags."""

    # (url, description)
    OFFICIAL_VARIANTS = [
        # Plain domain
        ("https://apollohospitals.com/",                  "apex, https"),
        ("http://apollohospitals.com/",                   "apex, http"),
        ("https://apollohospitals.com",                   "apex, no trailing slash"),
        # www prefix
        ("https://www.apollohospitals.com/",              "www, https"),
        ("http://www.apollohospitals.com/",               "www, http"),
        ("https://www.apollohospitals.com/doctors",       "www, with path"),
        # Sub-domain portals
        ("https://patient.apollohospitals.com/portal",   "patient subdomain"),
        ("https://appointments.apollohospitals.com/",    "appointments subdomain"),
        ("https://blog.apollohospitals.com/heart-health","blog subdomain"),
        # Other official brands
        ("https://medanta.org/",                          "medanta apex"),
        ("https://www.medanta.org/book",                  "medanta www"),
        ("https://practo.com/doctors",                    "practo apex"),
        ("https://www.practo.com/consult",                "practo www"),
        ("https://pmjay.gov.in/beneficiary/search",       "gov domain"),
        ("https://cowin.gov.in/",                         "cowin gov"),
        ("http://1mg.com/medicines",                      "1mg http"),
        ("https://www.1mg.com/medicines",                 "1mg www"),
        ("https://pharmeasy.in/order",                    "pharmeasy"),
        ("https://www.starhealth.in/claims",              "starhealth www"),
        ("https://hdfcergo.com/health",                   "hdfcergo apex"),
        ("https://www.hdfcergo.com/health",               "hdfcergo www"),
        ("https://lalpathlabs.com/book-test",             "lalpathlabs"),
        ("https://www.lalpathlabs.com/",                  "lalpathlabs www"),
        ("https://aiims.edu/",                            "aiims edu"),
        ("https://nimhans.ac.in/",                        "nimhans ac.in"),
    ]

    @pytest.mark.parametrize("url,desc", OFFICIAL_VARIANTS)
    def test_is_official_domain(self, url, desc):
        f = feat(url)
        assert f["is_official_domain"] == 1, \
            f"[{desc}] {url} should be official but is_official_domain=0"

    @pytest.mark.parametrize("url,desc", OFFICIAL_VARIANTS)
    def test_no_brand_typo_flags(self, url, desc):
        f = feat(url)
        assert f["brand_label_match_unofficial"] == 0, \
            f"[{desc}] {url} falsely flagged as brand_label_match_unofficial"
        assert f["brand_near_match_unofficial"] == 0, \
            f"[{desc}] {url} falsely flagged as brand_near_match_unofficial"
        assert f["brand_homoglyph"] == 0, \
            f"[{desc}] {url} falsely flagged as brand_homoglyph"

    @pytest.mark.parametrize("url,desc", OFFICIAL_VARIANTS)
    def test_no_unofficial_brand_token_flags(self, url, desc):
        f = feat(url)
        # brand_token_in_host_unofficial should be 0 — the host IS official
        assert f["brand_token_in_host_unofficial"] == 0, \
            f"[{desc}] {url} falsely flagged as brand_token_in_host_unofficial"

    @pytest.mark.parametrize("url,desc", OFFICIAL_VARIANTS)
    def test_indicator_layer_no_false_red_flags(self, url, desc):
        """Rule-based indicator layer must not emit any brand-typo red flags."""
        p = parse_url(url)
        f = extract_features(url)
        _, edit, closest = brand_similarity(p.label)
        extra = {"edit": edit, "closest_brand": closest,
                 "is_official": bool(f.get("is_official_domain", 0))}
        vals = pd.Series(f)
        red, _ = indicators(vals, p, extra)
        brand_red = {r["feature"] for r in red} & {
            "brand_label_match_unofficial", "brand_near_match_unofficial", "brand_homoglyph",
            "brand_token_in_host_unofficial",
        }
        assert not brand_red, \
            f"[{desc}] {url} has false brand red-flags: {brand_red}"


# ══════════════════════════════════════════════════════════════════════════════
# 2. @ obfuscation — browser reads the part AFTER @
# ══════════════════════════════════════════════════════════════════════════════

class TestAtObfuscation:
    AT_CASES = [
        "http://www.apollohospitals.com@evil.top/x",
        "http://www.hdfcergo.com@secure-update-center.xyz/login",
        "http://pmjay.gov.in@phishing-site.icu/verify",
        "https://medanta.org@login-verify.top/otp",
    ]

    @pytest.mark.parametrize("url", AT_CASES)
    def test_at_obfuscation_not_official(self, url):
        f = feat(url)
        assert f["is_official_domain"] == 0, \
            f"@ obfuscation URL should NOT be official: {url}"
        assert f["has_at_symbol"] == 1, \
            f"has_at_symbol should be 1: {url}"


# ══════════════════════════════════════════════════════════════════════════════
# 3. Brand name embedded in an unrelated domain
# ══════════════════════════════════════════════════════════════════════════════

class TestBrandInUnofficialDomain:
    CASES = [
        # (url, expected_flag, description)
        ("http://apollo-helpdesk.top/kyc",
         "brand_token_in_host_unofficial",  "brand token in host"),
        ("http://fortis-verify.xyz/login",
         "brand_token_in_host_unofficial",  "fortis token in host"),
        ("http://apollohospitals.com.evil.top/x",
         "official_domain_in_subdomain_or_path", "official domain in subdomain"),
        ("http://login.pmjay.gov.in.phishing.icu/otp",
         "official_domain_in_subdomain_or_path", "gov domain in subdomain"),
        ("http://evil.top/practo/verify",
         "brand_token_in_path_unofficial",  "brand token in path"),
        ("http://secure-login.practo.evil.top/",
         "brand_token_in_subdomain_unofficial", "brand token in subdomain"),
    ]

    @pytest.mark.parametrize("url,flag,desc", CASES)
    def test_flag_raised(self, url, flag, desc):
        f = feat(url)
        assert f[flag] == 1, f"[{desc}] expected {flag}=1 for {url}, got {f[flag]}"
        assert f["is_official_domain"] == 0, \
            f"[{desc}] {url} should NOT be official"


# ══════════════════════════════════════════════════════════════════════════════
# 4. Genuine typosquatting — must still be caught after fixes
# ══════════════════════════════════════════════════════════════════════════════

class TestGenuineTyposquats:
    """These are the attack patterns from the dataset generators.
    Every one must be caught by at least one brand-similarity flag
    and must NOT be marked is_official_domain=1."""

    CASES = [
        # (url, flag, description)
        # Homoglyph substitutions
        ("http://apoll0hospitals.com/login",    "brand_homoglyph",             "0->o homoglyph"),
        ("http://apoll0hospitals.com/login",    "brand_near_match_unofficial",  "0->o near match"),
        ("http://fort1shealthcare.com/",        "brand_homoglyph",             "1->i homoglyph fortis"),
        # Missing / extra letter
        ("http://medantta.org/book",            "brand_near_match_unofficial",  "medanta extra t"),
        ("http://narayanahealt.org/",           "brand_near_match_unofficial",  "narayana missing h"),
        ("http://lalpathlb.com/",               "brand_near_match_unofficial",  "lalpathlabs missing as"),
        # Exact brand label, wrong TLD (tld_swap)
        ("https://apollohospitals.xyz/",        "brand_label_match_unofficial", "apollo tld swap xyz"),
        ("http://medanta.click/book",           "brand_label_match_unofficial", "medanta tld swap click"),
        ("http://practo.top/consult",           "brand_label_match_unofficial", "practo tld swap top"),
        ("https://fortishealthcare.online/",    "brand_label_match_unofficial", "fortis tld swap online"),
        ("http://starhealth.icu/claims",        "brand_label_match_unofficial", "starhealth tld swap icu"),
        # Near match, wrong TLD
        ("http://medantta.com/",                "brand_near_match_unofficial",  "medanta near+wrong tld"),
    ]

    @pytest.mark.parametrize("url,flag,desc", CASES)
    def test_typosquat_flag_raised(self, url, flag, desc):
        f = feat(url)
        assert f[flag] == 1, \
            f"[{desc}] expected {flag}=1 for {url} — typosquat not caught"

    @pytest.mark.parametrize("url,flag,desc", CASES)
    def test_typosquat_not_official(self, url, flag, desc):
        f = feat(url)
        assert f["is_official_domain"] == 0, \
            f"[{desc}] typosquat {url} was incorrectly marked as official"


# ══════════════════════════════════════════════════════════════════════════════
# 5. describe() text sanity — no misleading output on official domains
# ══════════════════════════════════════════════════════════════════════════════

class TestDescribeText:

    def test_brand_min_edit_official_domain_text(self):
        """describe() must NOT say '0 character edits away' on an official domain
        in a way that implies it is a typosquat."""
        p = parse_url("https://www.apollohospitals.com/")
        extra = {"edit": 0, "closest_brand": "apollohospitals", "is_official": True}
        text = describe("brand_min_edit", 0, p, extra)
        # Must mention "official" and NOT imply it is suspicious
        assert "official" in text.lower(), \
            f"describe(brand_min_edit, official) should mention 'official', got: {text!r}"
        assert "typosquat" not in text.lower(), \
            f"describe(brand_min_edit, official) must not say typosquat: {text!r}"

    def test_brand_sim_official_domain_text(self):
        """describe() for brand_sim on an official domain should NOT read as suspicious."""
        p = parse_url("https://medanta.org/")
        extra = {"edit": 0, "closest_brand": "medanta", "is_official": True}
        text = describe("brand_sim", 100.0, p, extra)
        assert "official" in text.lower(), \
            f"describe(brand_sim, official) should mention 'official', got: {text!r}"

    def test_brand_near_match_unofficial_text(self):
        """describe() for a genuine typosquat must include 'typosquat' or 'edit'."""
        p = parse_url("http://medantta.org/")
        extra = {"edit": 1, "closest_brand": "medanta", "is_official": False}
        text = describe("brand_near_match_unofficial", 1, p, extra)
        assert any(w in text.lower() for w in ("typosquat", "edit", "character")), \
            f"describe(brand_near_match_unofficial) missing edit info: {text!r}"

    def test_brand_label_match_unofficial_text(self):
        """Exact brand label under unofficial domain must say 'unofficial'."""
        p = parse_url("https://apollohospitals.xyz/")
        extra = {"edit": 0, "closest_brand": "apollohospitals", "is_official": False}
        text = describe("brand_label_match_unofficial", 1, p, extra)
        assert "unofficial" in text.lower(), \
            f"describe(brand_label_match_unofficial) should say unofficial: {text!r}"


# ══════════════════════════════════════════════════════════════════════════════
# 6. Non-healthcare legitimate URLs — no spurious brand flags
# ══════════════════════════════════════════════════════════════════════════════

class TestNonHealthcareLegitimate:
    URLS = [
        "https://www.google.com/search?q=hospital",
        "https://www.wikipedia.org/wiki/Apollo",
        "https://github.com/health/repo",
        "https://stackoverflow.com/questions/123",
        "https://amazon.in/health-products",
        "https://www.ndtv.com/health/news",
    ]

    @pytest.mark.parametrize("url", URLS)
    def test_no_brand_unofficial_flags(self, url):
        f = feat(url)
        # These domains are not official healthcare brands
        assert f["brand_label_match_unofficial"] == 0, \
            f"False brand_label_match_unofficial on: {url}"
        assert f["brand_near_match_unofficial"] == 0, \
            f"False brand_near_match_unofficial on: {url}"
        assert f["brand_homoglyph"] == 0, \
            f"False brand_homoglyph on: {url}"


# ══════════════════════════════════════════════════════════════════════════════
# 7. www vs non-www — same registered domain, same features
# ══════════════════════════════════════════════════════════════════════════════

class TestWwwNormalization:
    PAIRS = [
        ("https://www.apollohospitals.com/doctors", "https://apollohospitals.com/doctors"),
        ("https://www.medanta.org/book",             "https://medanta.org/book"),
        ("http://www.practo.com/consult",            "http://practo.com/consult"),
        ("https://www.starhealth.in/claims",         "https://starhealth.in/claims"),
    ]

    @pytest.mark.parametrize("www_url,bare_url", PAIRS)
    def test_same_official_status(self, www_url, bare_url):
        fw = feat(www_url)
        fb = feat(bare_url)
        assert fw["is_official_domain"] == fb["is_official_domain"] == 1, \
            f"www and bare should both be official: {www_url} vs {bare_url}"

    @pytest.mark.parametrize("www_url,bare_url", PAIRS)
    def test_www_not_counted_as_subdomain(self, www_url, bare_url):
        """www should be stripped from num_subdomains count."""
        fw = feat(www_url)
        fb = feat(bare_url)
        assert fw["num_subdomains"] == fb["num_subdomains"], \
            f"www prefix inflates num_subdomains: {www_url}={fw['num_subdomains']} vs {bare_url}={fb['num_subdomains']}"


# ══════════════════════════════════════════════════════════════════════════════
# 8. HTTP vs HTTPS — scheme must not affect domain identity
# ══════════════════════════════════════════════════════════════════════════════

class TestHttpVsHttps:
    PAIRS = [
        ("http://apollohospitals.com/",  "https://apollohospitals.com/"),
        ("http://medanta.org/",          "https://medanta.org/"),
        ("http://pmjay.gov.in/",         "https://pmjay.gov.in/"),
        ("http://1mg.com/",              "https://1mg.com/"),
    ]

    @pytest.mark.parametrize("http_url,https_url", PAIRS)
    def test_official_status_independent_of_scheme(self, http_url, https_url):
        fh  = feat(http_url)
        fhs = feat(https_url)
        assert fh["is_official_domain"] == 1, \
            f"HTTP official domain not recognised: {http_url}"
        assert fhs["is_official_domain"] == 1, \
            f"HTTPS official domain not recognised: {https_url}"
        # Only has_https differs; brand flags must be identical
        for key in ("brand_label_match_unofficial", "brand_near_match_unofficial",
                    "brand_homoglyph", "brand_token_in_host_unofficial"):
            assert fh[key] == fhs[key] == 0, \
                f"{key} differs between HTTP and HTTPS for {http_url}"
