"""Dataset construction for HealthPhish X.

Three sources are combined:

1. ``curated``   - legitimate URLs for Indian healthcare organisations (official brand list),
                   plausible *unknown* legitimate healthcare sites, and generic legitimate sites.
2. ``synthetic`` - phishing URLs produced by eight documented attack-pattern generators
                   (typosquatting, combosquatting, subdomain abuse, path abuse, TLD swap, IP host,
                   scam-service domains, '@' obfuscation). Each row stores its ``technique`` so we can
                   run *leave-one-technique-out* evaluations that test generalisation to unseen attacks.
3. ``public``    - optional user-supplied public phishing / legitimate URL CSV
                   (e.g. PhishTank, OpenPhish, Kaggle phishing-URL datasets) via :func:`load_public_csv`.

IMPORTANT: sources 1-2 are *synthetic / curated*, not real-world captured phishing. Report them as
such. Replace or augment with real feeds for any claim about real-world performance.
"""
from __future__ import annotations

import random
import string
from pathlib import Path

import pandas as pd

from .brands import BRANDS
from .features import parse_url

LEGIT, PHISH = 0, 1

# ---------------------------------------------------------------------------------------------
# Legitimate URL generation
# ---------------------------------------------------------------------------------------------
_PATHS = {
    "hospital": ["", "/", "/doctors", "/doctors/cardiology", "/book-appointment", "/find-a-doctor",
                 "/departments/neurology", "/patient-portal/login", "/health-library/diabetes",
                 "/International-patients", "/contact-us", "/about-us", "/careers", "/blog/heart-health",
                 "/locations/bengaluru", "/health-check-packages", "/doctor/dr-ramesh-kumar-{n}"],
    "pharmacy": ["", "/", "/medicines", "/order-medicines", "/offers", "/health-articles/fever",
                 "/otc/vitamin-c-{n}", "/upload-prescription", "/my-orders", "/customer-service", "/login"],
    "diagnostics": ["", "/", "/book-test", "/lab-tests/thyroid-profile", "/health-packages",
                    "/download-report", "/home-sample-collection", "/centres/bengaluru", "/test/{n}", "/login"],
    "insurance": ["", "/", "/health-insurance/plans", "/claims", "/claims/cashless-hospitals",
                  "/renew-policy", "/buy-online", "/customer-portal/login", "/downloads/brochure-{n}.pdf",
                  "/network-hospitals"],
    "telemedicine": ["", "/", "/consult-online", "/doctors/bangalore/dentist", "/search?q=dermatologist",
                     "/health-feed", "/articles/sleep-hygiene", "/plus", "/login"],
    "government": ["", "/", "/en/about-us", "/home", "/beneficiary/search", "/hospital-search",
                   "/downloads/guidelines-{n}.pdf", "/en/faq", "/media/press-releases", "/login"],
}
_GENERIC_PATHS = ["", "/", "/about", "/contact", "/news/{n}", "/search?q=health", "/?utm_source=google&utm_medium=cpc",
                  "/blog/post-{n}", "/privacy-policy", "/terms"]
_LEGIT_SUBS = ["", "", "", "www.", "www.", "patient.", "portal.", "appointments.", "careers.", "blog.",
               "my.", "app.", "secure.", "news."]

_GENERIC_LEGIT = [
    "wikipedia.org", "github.com", "stackoverflow.com", "python.org", "who.int", "nih.gov", "mayoclinic.org",
    "webmd.com", "bbc.co.uk", "thehindu.com", "indiatimes.com", "ndtv.com", "flipkart.com", "amazon.in",
    "irctc.co.in", "incometax.gov.in", "uidai.gov.in", "india.gov.in", "sbi.co.in", "hdfcbank.com",
    "icicibank.com", "paytm.com", "zomato.com", "swiggy.com", "makemytrip.com", "rvce.edu.in", "iisc.ac.in",
    "iitb.ac.in", "nptel.ac.in", "coursera.org", "khanacademy.org", "medium.com", "nytimes.com", "reuters.com",
    "linkedin.com", "microsoft.com", "google.com", "apple.com", "mozilla.org", "cloudflare.com",
]

_PLACE = ["sunrise", "lotus", "greenvalley", "sri", "sai", "balaji", "ganga", "shanti", "city", "metro",
          "rainbowcare", "lifeline", "carewell", "medilife", "healwell", "vasavi", "krishna", "hope",
          "prime", "unity", "global", "bluecross", "swastik", "amrita", "janani", "pragati", "arogya",
          "nova", "orchid", "silverline", "tulasi", "vijaya", "mahaveer", "kaveri", "malnad", "deccan"]
_ORG = ["hospital", "hospitals", "clinic", "diagnostics", "pharmacy", "healthcare", "medicals", "labs",
        "polyclinic", "nursinghome", "eyecare", "dentalcare", "scancentre", "medicare"]
_ORG_TLDS = [".in", ".com", ".co.in", ".org", ".org.in", ".net", ".health"]


def _rand_id(rng: random.Random, n: int = 4) -> str:
    return "".join(rng.choices(string.digits, k=n))


def _fill(path: str, rng: random.Random) -> str:
    return path.replace("{n}", _rand_id(rng))


def _scheme(rng: random.Random, p_https: float) -> str:
    return "https://" if rng.random() < p_https else "http://"


def gen_legit_brand(rng: random.Random) -> tuple[str, str]:
    b = rng.choice(BRANDS)
    sub = rng.choice(_LEGIT_SUBS)
    path = _fill(rng.choice(_PATHS[b["category"]]), rng)
    if rng.random() < 0.15:
        path += ("&" if "?" in path else "?") + "ref=" + rng.choice(["nav", "footer", "email", "app"])
    return f"{_scheme(rng, 0.96)}{sub}{b['domain']}{path}", "official_brand"


def gen_legit_unknown_healthcare(rng: random.Random) -> tuple[str, str]:
    label = rng.choice(_PLACE) + rng.choice(["", "-"] if rng.random() < 0.1 else [""]) + rng.choice(_ORG)
    if rng.random() < 0.08:
        label += rng.choice(["24", "360", "247"])
    cat = rng.choice(list(_PATHS))
    path = _fill(rng.choice(_PATHS[cat] + _GENERIC_PATHS), rng)
    sub = rng.choice(["", "www.", "www.", "appointments.", "patient."])
    return f"{_scheme(rng, 0.88)}{sub}{label}{rng.choice(_ORG_TLDS)}{path}", "unknown_healthcare"


def gen_legit_generic(rng: random.Random) -> tuple[str, str]:
    dom = rng.choice(_GENERIC_LEGIT)
    path = _fill(rng.choice(_GENERIC_PATHS), rng)
    sub = rng.choice(["", "www.", "www.", "en.", "support.", "accounts."])
    return f"{_scheme(rng, 0.95)}{sub}{dom}{path}", "generic"


# ---------------------------------------------------------------------------------------------
# Phishing URL generation (eight attack-pattern generators)
# ---------------------------------------------------------------------------------------------
_PH_TLDS_SUSP = [".xyz", ".top", ".click", ".online", ".site", ".icu", ".club", ".live", ".buzz", ".shop",
                 ".work", ".cyou", ".rest", ".link", ".support", ".vip", ".cfd", ".sbs"]
_PH_TLDS_COMMON = [".com", ".in", ".net", ".org", ".co.in", ".info", ".co"]
_TERMS = ["appointment", "booking", "kyc-update", "claim", "refund", "helpdesk", "support", "care", "online",
          "login", "portal", "verify", "report", "reports", "cashless", "policy-renew", "otp-verify", "secure",
          "patient-login", "e-card", "registration", "update", "offer", "cashback", "ayushman-card"]
_PH_PATHS = ["/login", "/verify", "/otp", "/claim", "/book-appointment", "/patient-portal/login",
             "/update-kyc", "/refund-status", "/download-report", "/wp-content/uploads/verify.php",
             "/index.php?id={n}", "/secure/account", "/confirm-payment", "/helpdesk/ticket-{n}", "/login.html"]
_RAND_WORDS = ["secure", "service", "alert", "update", "myaccount", "support", "web", "official", "check",
               "member", "track", "zone", "center", "hub", "desk", "access", "verifyme", "docs", "get", "go"]
_SCAM_SERVICE = ["free-health-checkup", "ayushman-card-apply", "covid-certificate-download", "online-doctor-consult",
                 "lab-report-download", "health-insurance-refund", "medical-claim-status", "free-medicine-offer",
                 "cashless-card-activate", "doctor-appointment-fast", "pm-health-scheme", "aadhaar-health-id"]
_HOMOGLYPH_SUBS = {"o": "0", "l": "1", "i": "1", "e": "3", "s": "5", "m": "rn", "w": "vv", "a": "4"}


def _sub(rng: random.Random) -> str:
    """Same subdomain distribution as legitimate sites, so 'has a subdomain' is not a dataset shortcut."""
    return rng.choice(_LEGIT_SUBS)


def _typo(label: str, rng: random.Random) -> str:
    for _ in range(10):
        s = list(label)
        op = rng.choice(["omit", "dup", "swap", "homoglyph", "replace", "hyphen"])
        i = rng.randrange(len(s))
        if op == "omit" and len(s) > 4:
            del s[i]
        elif op == "dup":
            s.insert(i, s[i])
        elif op == "swap" and i < len(s) - 1:
            s[i], s[i + 1] = s[i + 1], s[i]
        elif op == "homoglyph":
            cands = [j for j, c in enumerate(s) if c in _HOMOGLYPH_SUBS]
            if cands:
                j = rng.choice(cands)
                s[j] = _HOMOGLYPH_SUBS[s[j]]
        elif op == "replace":
            s[i] = rng.choice(string.ascii_lowercase)
        elif op == "hyphen" and i > 1:
            s.insert(i, "-")
        out = "".join(s)
        if out != label:
            return out
    return label + "x"


def _rand_label(rng: random.Random) -> str:
    return rng.choice(_RAND_WORDS) + rng.choice(["", "-"]) + rng.choice(_RAND_WORDS) + rng.choice(["", "", _rand_id(rng, 2)])


def _ph_tld(rng: random.Random, p_susp: float = 0.45) -> str:
    return rng.choice(_PH_TLDS_SUSP) if rng.random() < p_susp else rng.choice(_PH_TLDS_COMMON)


def _ph_path(rng: random.Random, p_mimic: float = 0.4) -> str:
    return _fill(rng.choice(_PH_PATHS), rng) if rng.random() < 0.85 else ""


def gen_typosquat(rng):
    b = rng.choice(BRANDS)
    label = b["domain"].split(".")[0]
    for _ in range(rng.choice([1, 1, 2])):
        label = _typo(label, rng)
    tld = "." + b["domain"].split(".", 1)[1] if rng.random() < 0.55 else _ph_tld(rng)
    host = _sub(rng) + label + tld
    return f"{_scheme(rng, 0.6)}{host}{_ph_path(rng)}", "typosquat"


def gen_combosquat(rng):
    b = rng.choice(BRANDS)
    token = rng.choice(b["tokens"])
    term = rng.choice(_TERMS)
    label = f"{token}-{term}" if rng.random() < 0.6 else f"{term}-{token}"
    if rng.random() < 0.3:
        label = label.replace("-", "")
    return f"{_scheme(rng, 0.65)}{_sub(rng)}{label}{_ph_tld(rng)}{_ph_path(rng)}", "combosquat"


def gen_subdomain_abuse(rng):
    b = rng.choice(BRANDS)
    token = rng.choice(b["tokens"])
    mode = rng.choice(["fulldomain", "token", "login"])
    base = _rand_label(rng) + _ph_tld(rng, 0.55)
    if mode == "fulldomain":
        host = f"{b['domain']}.{base}"
    elif mode == "token":
        host = f"{token}.{rng.choice(_TERMS)}.{base}"
    else:
        host = f"login.{b['domain']}.{base}"
    return f"{_scheme(rng, 0.6)}{host}{_ph_path(rng)}", "subdomain_abuse"


def gen_path_abuse(rng):
    b = rng.choice(BRANDS)
    token = rng.choice(b["tokens"])
    host = _rand_label(rng) + _ph_tld(rng, 0.4)
    path = f"/{token}/{rng.choice(_TERMS)}" + rng.choice(["", "/index.html", "/login.php", f"?id={_rand_id(rng, 5)}"])
    return f"{_scheme(rng, 0.65)}{_sub(rng)}{host}{path}", "path_abuse"


def gen_tld_swap(rng):
    b = rng.choice(BRANDS)
    label = b["domain"].split(".")[0]
    orig_tld = "." + b["domain"].split(".", 1)[1]
    tld = rng.choice([t for t in _PH_TLDS_SUSP + _PH_TLDS_COMMON if t != orig_tld])
    return f"{_scheme(rng, 0.6)}{_sub(rng)}{label}{tld}{_ph_path(rng)}", "tld_swap"


def gen_ip_host(rng):
    ip = ".".join(str(rng.randint(11, 223)) for _ in range(4))
    b = rng.choice(BRANDS)
    port = rng.choice(["", "", ":8080", ":8443", ":3000"])
    path = f"/{rng.choice(b['tokens'])}/{rng.choice(_TERMS)}" if rng.random() < 0.6 else _ph_path(rng) or "/"
    return f"{rng.choice(['http://', 'http://', 'https://'])}{ip}{port}{path}", "ip_host"


def gen_scam_service(rng):
    parts = rng.sample(_SCAM_SERVICE, k=rng.choice([1, 1, 2]))
    label = "-".join(parts)
    if rng.random() < 0.3:
        label += "-" + rng.choice(["india", "online", "2026", "now", "apply"])
    tld = rng.choice(_PH_TLDS_SUSP) if rng.random() < 0.5 else rng.choice([".in", ".com", ".org", ".co.in"])
    return f"{_scheme(rng, 0.7)}{_sub(rng)}{label}{tld}{_ph_path(rng) or '/'}", "scam_service"


def gen_at_obfuscation(rng):
    b = rng.choice(BRANDS)
    evil = _rand_label(rng) + _ph_tld(rng, 0.5)
    shown = rng.choice([b["domain"], "www." + b["domain"]])
    return f"{_scheme(rng, 0.5)}{shown}@{evil}{_ph_path(rng) or '/'}", "at_obfuscation"


PHISH_GENERATORS = [gen_typosquat, gen_combosquat, gen_subdomain_abuse, gen_path_abuse, gen_tld_swap,
                    gen_ip_host, gen_scam_service, gen_at_obfuscation]
LEGIT_GENERATORS = [(gen_legit_brand, 0.50), (gen_legit_unknown_healthcare, 0.30), (gen_legit_generic, 0.20)]


def build_synthetic(n_legit: int = 3400, n_phish_per_technique: int = 425, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict] = []
    gens, weights = zip(*LEGIT_GENERATORS)
    for _ in range(n_legit):
        url, sub = rng.choices(gens, weights=weights)[0](rng)
        rows.append({"url": url, "label": LEGIT, "source": "curated", "technique": "legit_" + sub})
    for gen in PHISH_GENERATORS:
        for _ in range(n_phish_per_technique):
            url, tech = gen(rng)
            rows.append({"url": url, "label": PHISH, "source": "synthetic", "technique": tech})
    return clean(pd.DataFrame(rows))


# ---------------------------------------------------------------------------------------------
# Loading public data + cleaning
# ---------------------------------------------------------------------------------------------
_PHISH_LABELS = {"phishing", "phish", "bad", "malicious", "1", "-1", "yes", "true", "malware", "defacement"}
_LEGIT_LABELS = {"legitimate", "legit", "benign", "good", "0", "no", "false", "safe"}


def load_public_csv(path: str | Path, url_col: str = "url", label_col: str = "label",
                    max_per_class: int | None = 5000, seed: int = 42, source: str = "public") -> pd.DataFrame:
    """Load a public phishing/legit URL CSV. Label strings are mapped to 0 (legit) / 1 (phishing).

    Note: datasets disagree on label polarity (some use 1 = legitimate). Check your dataset's docs and,
    if needed, pre-map the column; unknown label values are dropped and reported.
    """
    df = pd.read_csv(path)
    if url_col not in df or label_col not in df:
        raise ValueError(f"Columns {url_col!r}/{label_col!r} not found; available: {list(df.columns)}")
    lab = df[label_col].astype(str).str.strip().str.lower()
    mapped = lab.map(lambda v: PHISH if v in _PHISH_LABELS else (LEGIT if v in _LEGIT_LABELS else None))
    dropped = int(mapped.isna().sum())
    if dropped:
        print(f"[load_public_csv] dropped {dropped} rows with unrecognised labels: {sorted(set(lab[mapped.isna()]))[:10]}")
    out = pd.DataFrame({"url": df[url_col].astype(str), "label": mapped}).dropna()
    out["label"] = out["label"].astype(int)
    if max_per_class:
        out = pd.concat([g.sample(min(len(g), max_per_class), random_state=seed) for _, g in out.groupby("label")])
    out["source"], out["technique"] = source, out["label"].map({LEGIT: "public_legit", PHISH: "public"})
    return clean(out.reset_index(drop=True))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove empty/invalid/duplicate URLs and inconsistent labels (as stated in the synopsis)."""
    n0 = len(df)
    df = df.dropna(subset=["url"]).copy()
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"].str.len().between(4, 2000)]
    df = df[~df["url"].str.contains(r"\s", regex=True)]
    hosts = df["url"].map(lambda u: parse_url(u).host)
    df = df[hosts.str.contains(r"[a-z0-9]", regex=True, na=False) & (hosts != "invalid")]
    df["_key"] = df["url"].str.lower().str.rstrip("/")
    conflict = df.groupby("_key")["label"].nunique()
    df = df[~df["_key"].isin(conflict[conflict > 1].index)]
    df = df.drop_duplicates("_key").drop(columns="_key")
    print(f"[clean] {n0} -> {len(df)} rows")
    return df.reset_index(drop=True)


def build_dataset(public_csv: str | None = None, **public_kwargs) -> pd.DataFrame:
    parts = [build_synthetic()]
    if public_csv:
        parts.append(load_public_csv(public_csv, **public_kwargs))
    df = pd.concat(parts, ignore_index=True)
    return clean(df)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build the HealthPhish X dataset")
    ap.add_argument("--public-csv", default=None, help="optional public URL dataset CSV")
    ap.add_argument("--url-col", default="url")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--out", default="data/healthphish_dataset.csv")
    a = ap.parse_args()
    d = build_dataset(a.public_csv, url_col=a.url_col, label_col=a.label_col) if a.public_csv else build_dataset()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False)
    print(d.groupby(["source", "label"]).size())
    print(d.groupby("technique").size())
