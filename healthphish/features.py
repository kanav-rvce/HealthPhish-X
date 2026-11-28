"""URL / domain / healthcare-specific feature extraction (fully offline, no network calls).

Feature groups
--------------
GENERAL     : generic URL & domain lexical features used by classical phishing detectors
HEALTHCARE  : healthcare keyword, urgency/sensitive keyword and domain-category features
BRAND       : similarity to known Indian healthcare organisations (impersonation signals)
"""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

from .brands import BRAND_LABELS, BRAND_TOKENS, OFFICIAL_DOMAINS
from .keywords import (
    CATEGORY_KEYWORDS, HEALTH_KEYWORDS, SECOND_LEVEL_SUFFIXES, SENSITIVE_KEYWORDS,
    SHORTENERS, SUSPICIOUS_TLDS, TRUSTED_SUFFIXES, URGENCY_KEYWORDS, kw_present,
)

GENERAL_FEATURES = [
    "url_length", "host_length", "path_length", "query_length", "num_dots", "num_hyphens_host",
    "num_digits_url", "digit_ratio", "num_special_chars", "num_subdomains", "host_entropy",
    "path_depth", "num_query_params", "has_https", "has_ip_host", "has_at_symbol", "has_port",
    "has_punycode", "double_slash_in_path", "is_shortener", "suspicious_tld", "trusted_tld",
    "longest_label_len", "host_has_digit_label", "tld_length",
]
HEALTHCARE_FEATURES = [
    "hc_kw_host", "hc_kw_path", "hc_kw_in_label", "urgency_kw", "sensitive_kw",
    "cat_hospital", "cat_pharmacy", "cat_diagnostics", "cat_insurance", "cat_telemedicine",
    "cat_government",
]
BRAND_FEATURES = [
    "brand_sim", "brand_min_edit", "is_official_domain", "brand_token_in_host_unofficial",
    "brand_token_in_subdomain_unofficial", "brand_token_in_path_unofficial",
    "official_domain_in_subdomain_or_path", "brand_homoglyph",
    "brand_label_match_unofficial", "brand_near_match_unofficial",
]
FEATURE_NAMES = GENERAL_FEATURES + HEALTHCARE_FEATURES + BRAND_FEATURES
FEATURE_GROUPS = {
    "General URL/domain": GENERAL_FEATURES,
    "Healthcare keywords": HEALTHCARE_FEATURES,
    "Brand similarity": BRAND_FEATURES,
}

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
# Primary homoglyph substitutions (character → most common look-alike)
_HOMOGLYPHS = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "$": "s", "@": "a"})
# Secondary map for digits that can impersonate two different letters (e.g. 1 → i OR l)
_HOMOGLYPH_ALTS: dict[str, list[str]] = {"1": ["l", "i"]}


@dataclass
class ParsedURL:
    raw: str
    scheme: str
    scheme_given: bool
    host: str
    port: int | None
    path: str
    query: str
    registered: str       # e.g. apollohospitals.com
    label: str            # e.g. apollohospitals
    suffix: str           # e.g. com / co.in
    subdomain: str        # e.g. www.patient
    is_ip: bool
    has_at: bool


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


def _looks_like_ip(host: str) -> bool:
    """Return True for strings that look like IPs — including out-of-range octets
    like 999.999.999.999 which ipaddress.ip_address() rejects but browsers treat
    as an attempted IP address. Catches the 4-octet dotted-decimal pattern."""
    return bool(re.fullmatch(r"\d{1,10}(?:\.\d{1,10}){3}", host))


# Unicode categories that have no business being in a domain label.
# Presence of these characters in a parsed hostname is a strong suspicion signal.
_UNICODE_SUSPICION_RE = re.compile(
    r"[\u00ad"           # soft hyphen (invisible)
    r"\u200b-\u200f"     # zero-width space / non-joiners / LTR/RTL marks
    r"\u2028\u2029"      # line/paragraph separators
    r"\ufeff"            # BOM
    r"\u0300-\u036f"     # combining diacritics (can overlay legit chars)
    r"]"
)


def split_host(host: str) -> tuple[str, str, str, str]:
    """Return (registered_domain, label, suffix, subdomain) using a small offline suffix table."""
    labels = [p for p in host.split(".") if p]
    if len(labels) <= 1:
        return host, host, "", ""
    last2 = ".".join(labels[-2:])
    if last2 in SECOND_LEVEL_SUFFIXES and len(labels) >= 3:
        suffix, label, sub = last2, labels[-3], labels[:-3]
    else:
        suffix, label, sub = labels[-1], labels[-2], labels[:-2]
    return f"{label}.{suffix}", label, suffix, ".".join(sub)


def parse_url(url: str) -> ParsedURL:
    raw = (url or "").strip()
    scheme_given = bool(_SCHEME_RE.match(raw))
    work = raw if scheme_given else "http://" + raw
    has_at = "@" in work.split("://", 1)[1].split("/", 1)[0]
    try:
        parts = urlsplit(work)
        host = (parts.hostname or "").lower()
        # Strip invisible / confusable Unicode control characters from the hostname.
        # These have no legitimate use in domain names and are used in homograph attacks.
        host = _UNICODE_SUSPICION_RE.sub("", host)
        try:
            port = parts.port  # raises ValueError if port > 65535
        except ValueError:
            # Port is syntactically present but out-of-range (e.g. :99999).
            # Treat as a non-standard port so has_port fires correctly.
            port = -1          # sentinel: "present but invalid"
    except ValueError:
        parts, host, port = urlsplit("http://invalid"), "invalid", None
    is_ip = _is_ip(host) or _looks_like_ip(host)
    if is_ip:
        registered, label, suffix, sub = host, host, "", ""
    else:
        registered, label, suffix, sub = split_host(host)
    return ParsedURL(
        raw=raw, scheme=(parts.scheme or "http").lower(), scheme_given=scheme_given, host=host,
        port=port, path=parts.path or "", query=parts.query or "", registered=registered,
        label=label, suffix=suffix, subdomain=sub, is_ip=is_ip, has_at=has_at,
    )


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text) if t}


def _count_kw(text: str, kws: list[str]) -> int:
    toks = _tokens(text)
    return sum(1 for kw in kws if kw_present(text, kw, toks))


def _normalise(label: str) -> str:
    return label.translate(_HOMOGLYPHS).replace("rn", "m").replace("vv", "w")


def _normalise_all(label: str) -> list[str]:
    """Return every candidate normalisation produced by all homoglyph alt mappings.
    For a label with N ambiguous digits there are at most 2^N candidates; in practice
    brand labels have at most one or two such digits so this stays cheap.
    """
    candidates = {label.translate(_HOMOGLYPHS).replace("rn", "m").replace("vv", "w")}
    # Also try each alt substitution for ambiguous chars
    for ch, alts in _HOMOGLYPH_ALTS.items():
        if ch in label:
            for alt in alts:
                cand = label.replace(ch, alt)
                candidates.add(cand.translate(_HOMOGLYPHS).replace("rn", "m").replace("vv", "w"))
    return list(candidates)


def brand_similarity(label: str) -> tuple[float, int, str]:
    """Return (max similarity 0-100, min RAW edit distance, closest brand label) vs known brand labels.

    Similarity considers all homoglyph-normalised forms so that 'apoll0hospitals' scores as a
    near-perfect look-alike of 'apollohospitals', and 'fort1shealthcare' is caught via both
    the 1→l and 1→i normalisation candidates.
    """
    if not label:
        return 0.0, 15, ""
    norms = _normalise_all(label)
    best_sim, best_edit, best_label = 0.0, 99, ""
    for b in BRAND_LABELS:
        nb = _normalise(b)
        sim = fuzz.ratio(label, b)
        for norm in norms:
            sim = max(sim, fuzz.ratio(norm, nb))
        edit = Levenshtein.distance(label, b)
        if sim > best_sim or (sim == best_sim and edit < best_edit):
            best_sim, best_label = sim, b
        best_edit = min(best_edit, edit)
    return float(best_sim), int(min(best_edit, 15)), best_label


def is_homoglyph_of_brand(label: str) -> bool:
    """True if ANY normalised form of label exactly matches a normalised brand label
    while the raw label itself differs from that brand."""
    norms = _normalise_all(label)
    for b in BRAND_LABELS:
        nb = _normalise(b)
        if label != b and any(n == nb for n in norms):
            return True
    return False


def closest_brand_domain(label: str) -> str | None:
    """Official domain whose label is closest to `label` (used by the what-if module)."""
    _, _, best = brand_similarity(label)
    for d in OFFICIAL_DOMAINS:
        if d.split(".")[0] == best:
            return d
    return None


def extract_features(url: str) -> dict[str, float]:
    p = parse_url(url)
    full = p.raw.lower()
    host, path_q = p.host, (p.path + ("?" + p.query if p.query else "")).lower()
    sub = p.subdomain.lower()
    tld = p.suffix

    labels = [l for l in host.split(".") if l]
    digits = sum(c.isdigit() for c in full)
    f: dict[str, float] = {}

    # ---------------- general ----------------
    f["url_length"] = len(full)
    f["host_length"] = len(host)
    f["path_length"] = len(p.path)
    f["query_length"] = len(p.query)
    f["num_dots"] = full.count(".")
    f["num_hyphens_host"] = host.count("-")
    f["num_digits_url"] = digits
    f["digit_ratio"] = digits / max(len(full), 1)
    f["num_special_chars"] = sum(full.count(c) for c in "@?&=_%~#$!*")
    f["num_subdomains"] = len([s for s in sub.split(".") if s and s != "www"]) if sub else 0
    f["host_entropy"] = _entropy(host)
    f["path_depth"] = len([s for s in p.path.split("/") if s])
    f["num_query_params"] = len([q for q in p.query.split("&") if q]) if p.query else 0
    f["has_https"] = int(p.scheme == "https")
    f["has_ip_host"] = int(p.is_ip)
    f["has_at_symbol"] = int(p.has_at)
    # has_port: non-standard port OR a port that is syntactically present but out-of-range
    # (sentinel -1 from parse_url).  Standard ports 80/443 are excluded.
    f["has_port"] = int(
        p.port is not None
        and p.port not in (80, 443)
    ) if p.port != -1 else 1    # out-of-range port sentinel → always flag
    # has_punycode: xn-- label (IDN) OR non-ASCII characters remaining in the host
    # after invisible-char stripping (IDN homograph / mixed-script attack).
    f["has_punycode"] = int("xn--" in host or not host.isascii())
    f["double_slash_in_path"] = int("//" in p.path)
    f["is_shortener"] = int(p.registered in SHORTENERS)
    f["suspicious_tld"] = int(tld.split(".")[-1] in SUSPICIOUS_TLDS) if tld else 0
    f["trusted_tld"] = int(tld in TRUSTED_SUFFIXES)
    f["longest_label_len"] = max((len(l) for l in labels), default=0)
    f["host_has_digit_label"] = int(any(any(c.isdigit() for c in l) for l in labels) and not p.is_ip)
    f["tld_length"] = len(tld.split(".")[-1]) if tld else 0

    # ---------------- healthcare keywords ----------------
    host_text = host if not p.is_ip else ""
    f["hc_kw_host"] = _count_kw(host_text, HEALTH_KEYWORDS)
    f["hc_kw_path"] = _count_kw(path_q, HEALTH_KEYWORDS)
    f["hc_kw_in_label"] = _count_kw(p.label.lower() if not p.is_ip else "", HEALTH_KEYWORDS)
    f["urgency_kw"] = _count_kw(host_text + " " + path_q, URGENCY_KEYWORDS)
    f["sensitive_kw"] = _count_kw(host_text + " " + path_q, SENSITIVE_KEYWORDS)
    all_text = host_text + " " + path_q
    all_tok = _tokens(all_text)
    for cat, kws in CATEGORY_KEYWORDS.items():
        f[f"cat_{cat}"] = int(any(kw_present(all_text, k, all_tok) for k in kws))

    # ---------------- brand similarity ----------------
    # Normalise: strip www from subdomain before any brand comparison so that
    # www.apollohospitals.com and apollohospitals.com are treated identically.
    official = p.registered in OFFICIAL_DOMAINS
    is_official = official and not p.has_at   # @ obfuscation voids official status

    if p.is_ip:
        sim, edit = 0.0, 15
    elif is_official:
        # On a confirmed official domain the raw similarity score is always 100 / edit 0
        # which adds no discriminative signal and makes the occlusion table misleading.
        # Store the real values (they are factually correct) but they are only interpretable
        # alongside is_official_domain=1.  The explain layer uses is_official_domain to
        # suppress misleading "X edits from brand" descriptions.
        sim, edit, _ = brand_similarity(p.label.lower())
    else:
        sim, edit, _ = brand_similarity(p.label.lower())
        # Subdomain look-alike is a weaker but real impersonation signal; only consider
        # non-www subdomains to avoid inflating sim on legitimate patient.brand.com portals.
        non_www_subs = [s for s in sub.split(".") if s and s.lower() != "www"]
        for sl in non_www_subs:
            s2, _, _ = brand_similarity(sl)
            sim = max(sim, s2 * 0.9)

    f["brand_sim"] = sim
    f["brand_min_edit"] = edit
    f["is_official_domain"] = int(is_official)

    host_flat = host.replace("-", "").replace(".", "")
    path_flat = path_q.replace("-", "").replace("/", "").replace(".", "")
    # For subdomain brand-token check, exclude bare "www" to avoid false hits on
    # www.brand.com portals treated as unofficial (they are already caught by is_official_domain).
    sub_no_www = ".".join(s for s in sub.split(".") if s.lower() != "www")
    sub_flat   = sub_no_www.replace("-", "").replace(".", "")

    unofficial = not is_official
    f["brand_token_in_host_unofficial"]      = int(unofficial and any(t in host_flat for t in BRAND_TOKENS))
    f["brand_token_in_subdomain_unofficial"] = int(unofficial and bool(sub_no_www) and any(t in sub_flat for t in BRAND_TOKENS))
    f["brand_token_in_path_unofficial"]      = int(unofficial and any(t in path_flat for t in BRAND_TOKENS))
    f["official_domain_in_subdomain_or_path"] = int(
        unofficial and any(
            d in (sub + " " + path_q + " " + p.raw.lower().split("@")[0])
            for d in OFFICIAL_DOMAINS
        )
    )
    f["brand_homoglyph"] = int(unofficial and (not p.is_ip) and is_homoglyph_of_brand(p.label.lower()))

    # Same/near-same brand label under a domain that is NOT the official one.
    # Guard: only flag when the domain is genuinely unofficial (not when is_official).
    # brand_near_match_unofficial additionally requires a non-www non-empty subdomain
    # path to avoid penalising www.brand.com variants parsed with subdomain='www' that
    # somehow miss the official set.
    f["brand_label_match_unofficial"] = int(unofficial and not p.is_ip and edit == 0)
    f["brand_near_match_unofficial"]  = int(unofficial and not p.is_ip and 0 < edit <= 2 and len(p.label) >= 6)
    return f


def extract_matrix(urls) -> pd.DataFrame:
    rows = [extract_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)
