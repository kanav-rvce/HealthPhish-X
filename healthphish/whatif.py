"""What-if / sensitivity analysis: how does the risk score move when URL characteristics change?

Two complementary views
-----------------------
1. URL-level scenarios  - apply a concrete edit to the URL text (e.g. switch to HTTPS, drop the
                          subdomains, correct a typo to the nearest official domain) and re-score it.
2. Feature-level        - override individual feature values directly (sliders in the GUI).
                          Features are treated independently, so combinations can be unrealistic
                          (e.g. url_length shorter than host_length); use for sensitivity, not as proof.

This module is intended for studying model behaviour and educating users about which URL traits drive
risk. Scenario results are model sensitivities, not guarantees of real-world safety.
"""
from __future__ import annotations

import pandas as pd

from .features import ParsedURL, brand_similarity, closest_brand_domain, parse_url
from .explain import RiskExplainer


def rebuild(p: ParsedURL, scheme: str | None = None, host: str | None = None, path: str | None = None,
            query: str | None = None) -> str:
    h = host if host is not None else p.host
    port = f":{p.port}" if p.port and (host is None) else ""
    pa = p.path if path is None else path
    q = p.query if query is None else query
    return f"{scheme or p.scheme}://{h}{port}{pa}{('?' + q) if q else ''}"


def _swap_tld(p: ParsedURL, tld: str) -> str | None:
    if p.is_ip or not p.label:
        return None
    sub = f"{p.subdomain}." if p.subdomain else ""
    return rebuild(p, host=f"{sub}{p.label}.{tld}")


def _fix_to_official(p: ParsedURL) -> str | None:
    if p.is_ip or not p.label:
        return None
    official = closest_brand_domain(p.label.lower())
    _, edit, _ = brand_similarity(p.label.lower())
    if not official or edit > 3 or p.registered == official:
        return None
    return rebuild(p, host=f"www.{official}", scheme="https")


SCENARIOS = {
    "use_https": ("Switch to HTTPS", lambda p: rebuild(p, scheme="https") if p.scheme != "https" else None),
    "use_http": ("Downgrade to HTTP", lambda p: rebuild(p, scheme="http") if p.scheme != "http" else None),
    "drop_subdomains": ("Remove all subdomains", lambda p: rebuild(p, host=p.registered) if p.subdomain and not p.is_ip else None),
    "drop_path_query": ("Remove path and query string", lambda p: rebuild(p, path="", query="") if (p.path or p.query) else None),
    "drop_query": ("Remove query string only", lambda p: rebuild(p, query="") if p.query else None),
    "tld_in": ("Change TLD to .in", lambda p: _swap_tld(p, "in") if p.suffix != "in" else None),
    "tld_xyz": ("Change TLD to .xyz", lambda p: _swap_tld(p, "xyz") if p.suffix != "xyz" else None),
    "add_login_path": ("Add /login-verify to the path", lambda p: rebuild(p, path=p.path.rstrip("/") + "/login-verify")),
    "add_urgency_label": ("Append '-verify-update' to the domain name",
                          lambda p: None if p.is_ip else rebuild(p, host=(f"{p.subdomain}." if p.subdomain else "") + f"{p.label}-verify-update.{p.suffix}")),
    "add_subdomain": ("Prefix a 'secure-login' subdomain", lambda p: None if p.is_ip else rebuild(p, host=f"secure-login.{p.host}")),
    "fix_to_official": ("Correct domain to the closest official brand domain", _fix_to_official),
}


def whatif_scenarios(explainer: RiskExplainer, url: str, names: list[str] | None = None) -> pd.DataFrame:
    """Score the original URL and each applicable scenario. Returns one row per scenario."""
    p = parse_url(url)
    base = float(explainer.proba(explainer.vector(url))[0])
    rows = [{"scenario": "Original URL", "url": url, "risk": base, "delta": 0.0, "level": explainer.level(base)}]
    for key in (names or list(SCENARIOS)):
        label, fn = SCENARIOS[key]
        new = fn(p)
        if not new or new == url:
            continue
        r = float(explainer.proba(explainer.vector(new))[0])
        rows.append({"scenario": label, "url": new, "risk": r, "delta": r - base, "level": explainer.level(r)})
    return pd.DataFrame(rows)


def whatif_features(explainer: RiskExplainer, url: str, overrides: dict[str, float]) -> dict:
    """Override raw feature values and re-score (feature-space sensitivity)."""
    x = explainer.vector(url)
    base = float(explainer.proba(x)[0])
    x2 = x.copy()
    for k, v in overrides.items():
        if k not in x2.columns:
            raise KeyError(f"Unknown feature {k!r}")
        x2[k] = v
    new = float(explainer.proba(x2)[0])
    return {"base_risk": base, "new_risk": new, "delta": new - base, "level": explainer.level(new)}
