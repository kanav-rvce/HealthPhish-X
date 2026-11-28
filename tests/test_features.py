import pytest

from healthphish.features import (FEATURE_NAMES, brand_similarity, closest_brand_domain, extract_features,
                                  parse_url, split_host)


def test_feature_vector_is_complete_and_numeric():
    f = extract_features("https://www.apollohospitals.com/doctors")
    assert list(f) == FEATURE_NAMES
    assert all(isinstance(v, (int, float)) for v in f.values())


@pytest.mark.parametrize("host,expected", [
    ("www.apollohospitals.com", ("apollohospitals.com", "apollohospitals", "com", "www")),
    ("esanjeevani.mohfw.gov.in", ("mohfw.gov.in", "mohfw", "gov.in", "esanjeevani")),
    ("a.b.example.co.in", ("example.co.in", "example", "co.in", "a.b")),
])
def test_split_host(host, expected):
    assert split_host(host) == expected


def test_parse_handles_missing_scheme_and_garbage():
    p = parse_url("apollohospitals.com/login")
    assert not p.scheme_given and p.host == "apollohospitals.com"
    for bad in ["", "   ", "http://", "http://[::1", "not a url at all"]:
        extract_features(bad)  # must not raise


def test_official_domain_detected():
    assert extract_features("https://www.apollohospitals.com/")["is_official_domain"] == 1
    assert extract_features("https://esanjeevani.mohfw.gov.in/")["is_official_domain"] == 1
    assert extract_features("https://apollohospitals.xyz/")["is_official_domain"] == 0


def test_impersonation_signals():
    f = extract_features("http://apollohospitals.com.verify-login.top/otp")
    assert f["official_domain_in_subdomain_or_path"] == 1 and f["suspicious_tld"] == 1 and f["has_https"] == 0
    f = extract_features("http://apoll0hospitals.com/login")
    assert f["brand_homoglyph"] == 1 and f["brand_min_edit"] == 1
    f = extract_features("https://apollohospitals.xyz/")
    assert f["brand_label_match_unofficial"] == 1
    f = extract_features("http://www.hdfcergo.com@evil.top/x")
    assert f["has_at_symbol"] == 1 and f["is_official_domain"] == 0


def test_ip_host():
    f = extract_features("http://103.45.12.88:8080/practo/login")
    assert f["has_ip_host"] == 1 and f["has_port"] == 1 and f["brand_sim"] == 0


def test_brand_similarity_and_closest():
    sim, edit, label = brand_similarity("medantta")
    assert label == "medanta" and edit == 1 and sim > 90
    assert closest_brand_domain("medantta") == "medanta.org"
    assert brand_similarity("")[0] == 0
