import pandas as pd
import pytest

from healthphish.brands import OFFICIAL_DOMAINS
from healthphish.dataset import build_synthetic, clean, load_public_csv
from healthphish.features import parse_url


@pytest.fixture(scope="module")
def df():
    return build_synthetic(n_legit=400, n_phish_per_technique=50, seed=1)


def test_no_duplicates_and_valid_labels(df):
    assert df["url"].str.lower().str.rstrip("/").is_unique
    assert set(df["label"]) == {0, 1}
    assert df["technique"].nunique() >= 10


def test_phishing_never_uses_official_registered_domain(df):
    ph = df[df.label == 1]
    for u in ph["url"]:
        assert parse_url(u).registered not in OFFICIAL_DOMAINS or "@" in u, u


def test_generation_is_reproducible():
    a = build_synthetic(100, 10, seed=3)
    b = build_synthetic(100, 10, seed=3)
    assert a["url"].tolist() == b["url"].tolist()


def test_clean_drops_invalid_duplicates_and_conflicts():
    raw = pd.DataFrame({"url": ["http://a.com/x", "http://a.com/x/", "http://b.com", "http://b.com", "bad url", "", None],
                        "label": [0, 0, 0, 1, 1, 1, 1]})
    out = clean(raw)
    assert out["url"].tolist() == ["http://a.com/x"]  # dup merged; conflicting b.com removed; invalid dropped


def test_load_public_csv_maps_labels(tmp_path):
    p = tmp_path / "pub.csv"
    pd.DataFrame({"URL": ["http://x.com/a", "http://y.org/b", "http://z.net/c"],
                  "status": ["phishing", "legitimate", "weird"]}).to_csv(p, index=False)
    out = load_public_csv(p, url_col="URL", label_col="status")
    assert dict(zip(out["url"], out["label"])) == {"http://x.com/a": 1, "http://y.org/b": 0}
    with pytest.raises(ValueError):
        load_public_csv(p, url_col="nope")


# ── New tests ──────────────────────────────────────────────────────────────────

def test_all_eight_phishing_techniques_present(df):
    """Every generator must produce at least one URL after cleaning."""
    expected = {
        "typosquat", "combosquat", "subdomain_abuse", "path_abuse",
        "tld_swap", "ip_host", "scam_service", "at_obfuscation",
    }
    actual = set(df.loc[df.label == 1, "technique"].unique())
    assert expected <= actual, f"Missing techniques: {expected - actual}"


def test_three_legit_sources_present(df):
    """Legitimate set must include official brands, unknown healthcare, and generic sites."""
    expected = {"legit_official_brand", "legit_unknown_healthcare", "legit_generic"}
    actual = set(df.loc[df.label == 0, "technique"].unique())
    assert expected <= actual, f"Missing legit sources: {expected - actual}"


def test_class_balance_reasonable(df):
    """Phishing share should be between 40% and 65% — not a degenerate split."""
    share = df["label"].mean()
    assert 0.40 <= share <= 0.65, f"Unexpected phishing share: {share:.2%}"


def test_subdomain_distribution_parity(df):
    """v2 data fix: phishing URLs must share a realistic subdomain distribution with legitimate URLs.

    Specifically, the share of phishing URLs that have *zero* subdomains must not be
    more than 30 percentage points higher than the legitimate share.  Before the fix,
    legit URLs had common subdomains (patient., portal., www.) while phishing URLs had
    none, making 'num_subdomains == 0' a dataset shortcut the model exploited.
    """
    from healthphish.features import extract_features

    legit_ph  = df[df.label == 0]["url"].head(100)
    phish_ph  = df[df.label == 1]["url"].head(100)

    legit_no_sub = sum(1 for u in legit_ph if extract_features(u)["num_subdomains"] == 0)
    phish_no_sub = sum(1 for u in phish_ph if extract_features(u)["num_subdomains"] == 0)

    legit_rate = legit_no_sub / len(legit_ph)
    phish_rate = phish_no_sub / len(phish_ph)
    gap = phish_rate - legit_rate
    assert gap <= 0.30, (
        f"Phishing 'no subdomain' rate ({phish_rate:.1%}) is {gap:.1%} above "
        f"legit ({legit_rate:.1%}) — subdomain distribution parity fix may have regressed"
    )


def test_technique_counts_roughly_equal(df):
    """Each phishing technique should have a similar number of URLs (within 3x of the min)."""
    counts = df.loc[df.label == 1, "technique"].value_counts()
    assert counts.max() <= counts.min() * 3, \
        f"Technique imbalance too large: min={counts.min()} max={counts.max()}\n{counts}"


def test_no_whitespace_or_empty_urls(df):
    """Cleaning must have removed all empty/whitespace URLs."""
    assert not df["url"].str.strip().eq("").any(), "Empty URL found after cleaning"
    assert not df["url"].str.contains(r"\s", regex=True).any(), "Whitespace in URL found after cleaning"


def test_url_length_bounds(df):
    """All URLs should be within the cleaning filter bounds (4–2000 chars)."""
    lengths = df["url"].str.len()
    assert lengths.ge(4).all(),    f"URL shorter than 4 chars found: {lengths.min()}"
    assert lengths.le(2000).all(), f"URL longer than 2000 chars found: {lengths.max()}"


def test_at_obfuscation_urls_have_at_symbol(df):
    """All at_obfuscation phishing rows must contain '@' in the URL."""
    at_rows = df[df["technique"] == "at_obfuscation"]
    assert not at_rows.empty, "No at_obfuscation rows in dataset"
    assert at_rows["url"].str.contains("@").all(), \
        "at_obfuscation row missing '@' symbol"


def test_ip_host_urls_use_numeric_host(df):
    """All ip_host phishing rows must have an IP address as the host."""
    import re
    ip_rows = df[df["technique"] == "ip_host"]
    assert not ip_rows.empty, "No ip_host rows in dataset"
    ip_re = re.compile(r"://(\d{1,3}\.){3}\d{1,3}")
    assert ip_rows["url"].str.contains(ip_re).all(), \
        "ip_host row without numeric IP host found"
