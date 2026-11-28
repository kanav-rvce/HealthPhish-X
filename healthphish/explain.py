"""Interpretable risk assessment for a single URL.

Method: model-agnostic *occlusion* attribution. For each feature we replace its value with the median of
legitimate training URLs (a neutral reference) and measure how much the predicted phishing probability
drops. Positive impact => the feature pushes the URL towards "phishing". Features are also grouped
(General / Healthcare keywords / Brand similarity) to show which evidence family drives the score.

Caveat: occlusion of single features under-reports effects of strongly correlated features; the grouped
view and the human-readable rule texts help compensate.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import FEATURE_GROUPS, FEATURE_NAMES, brand_similarity, extract_features, parse_url

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "healthphish_model.joblib"


def _fmt(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.2f}"


def describe(name: str, value: float, p, extra: dict) -> str:
    """Human-readable sentence for a feature value."""
    v = value
    brand    = extra.get("closest_brand", "")
    official = extra.get("is_official", False)   # True when is_official_domain==1

    # brand_sim / brand_min_edit need different wording when the domain IS official,
    # because sim=100 / edit=0 is expected and not suspicious in that context.
    if name == "brand_sim":
        if official:
            return f"Domain similarity to '{brand}' is {v:.0f}% — domain is the official one"
        return f"Domain is {v:.0f}% similar to known brand '{brand}'"

    if name == "brand_min_edit":
        if official:
            return f"Domain is the official '{brand}' domain (0 edits)"
        return f"Closest brand domain is {_fmt(v)} character edit(s) away from '{brand}'"

    table = {
        "is_official_domain": (f"'{p.registered}' is a known official healthcare domain" if v else
                               f"'{p.registered}' is not in the list of known official healthcare domains"),
        "brand_label_match_unofficial": f"Uses the exact brand name '{p.label}' but under an unofficial domain '{p.registered}'",
        "brand_near_match_unofficial": f"Domain name '{p.label}' is only {extra.get('edit')} character edit(s) away from known brand '{brand}' — possible typosquat",
        "brand_homoglyph": f"Look-alike characters (e.g. 0 for o, 1 for l) mimic the brand '{brand}'",
        "brand_token_in_host_unofficial": "A known healthcare brand name appears in the hostname of an unofficial domain",
        "brand_token_in_subdomain_unofficial": "A healthcare brand name is placed in the subdomain of an unrelated domain",
        "brand_token_in_path_unofficial": "A healthcare brand name appears in the URL path of an unrelated domain",
        "official_domain_in_subdomain_or_path": "An official domain name is embedded in the subdomain/path/user-info to look genuine",
        "suspicious_tld": f"Uses a TLD frequently abused in phishing (.{p.suffix.split('.')[-1]})",
        "trusted_tld": f"Government/academic suffix (.{p.suffix})",
        "has_ip_host": "Host is a raw IP address instead of a domain name",
        "has_at_symbol": "Contains '@' — everything before it is ignored by browsers (deceptive user-info trick)",
        "has_https": "Uses HTTPS" if v else "Does not use HTTPS (or no scheme given)",
        "has_port": f"Non-standard port {p.port}",
        "has_punycode": "Internationalised (punycode) domain — can hide look-alike characters",
        "is_shortener": "Known URL-shortening service hides the real destination",
        "num_subdomains": f"{_fmt(v)} subdomain level(s)",
        "num_hyphens_host": f"{_fmt(v)} hyphen(s) in hostname",
        "url_length": f"URL length is {_fmt(v)} characters",
        "host_length": f"Hostname length is {_fmt(v)} characters",
        "host_entropy": f"Hostname randomness (entropy) is {v:.2f}",
        "hc_kw_host": f"{_fmt(v)} healthcare keyword(s) in the hostname",
        "hc_kw_path": f"{_fmt(v)} healthcare keyword(s) in the path/query",
        "hc_kw_in_label": f"{_fmt(v)} healthcare keyword(s) inside the domain name itself",
        "urgency_kw": f"{_fmt(v)} urgency/lure keyword(s) (verify, claim, refund, free …)",
        "sensitive_kw": f"{_fmt(v)} credential/sensitive keyword(s) (login, otp, kyc, aadhaar …)",
        "num_digits_url": f"{_fmt(v)} digits in URL",
        "digit_ratio": f"Digit ratio {v:.2f}",
        "path_depth": f"Path depth {_fmt(v)}",
        "num_special_chars": f"{_fmt(v)} special character(s)",
        "double_slash_in_path": "Double slash in path (possible redirect trick)",
    }
    for cat in ("hospital", "pharmacy", "diagnostics", "insurance", "telemedicine", "government"):
        table[f"cat_{cat}"] = f"URL contains {cat}-related terms"
    return table.get(name, f"{name} = {_fmt(v)}")


RED_FLAG_FEATURES = [
    "brand_label_match_unofficial", "brand_near_match_unofficial", "brand_homoglyph",
    "brand_token_in_host_unofficial", "brand_token_in_subdomain_unofficial", "brand_token_in_path_unofficial",
    "official_domain_in_subdomain_or_path", "has_ip_host", "has_at_symbol", "suspicious_tld", "has_punycode",
    "is_shortener", "has_port",
]
GREEN_FLAG_FEATURES = ["is_official_domain", "trusted_tld"]


def indicators(vals: pd.Series, p, extra: dict) -> tuple[list[dict], list[dict]]:
    """Rule-based indicators detected in the URL (independent of the model's attribution)."""
    red, green = [], []
    for n in RED_FLAG_FEATURES:
        if vals[n] >= 1:
            red.append({"feature": n, "text": describe(n, vals[n], p, extra)})
    if vals["has_https"] == 0:
        red.append({"feature": "has_https", "text": describe("has_https", 0, p, extra)})
    for n in ("urgency_kw", "sensitive_kw"):
        if vals[n] >= 1:
            red.append({"feature": n, "text": describe(n, vals[n], p, extra)})
    for n in GREEN_FLAG_FEATURES:
        if vals[n] >= 1:
            green.append({"feature": n, "text": describe(n, vals[n], p, extra)})
    if vals["has_https"] == 1:
        green.append({"feature": "has_https", "text": "Uses HTTPS (note: many phishing sites also use HTTPS)"})
    return red, green


class RiskExplainer:
    def __init__(self, model_path: str | Path | None = None, bundle: dict | None = None):
        self.bundle = bundle or joblib.load(model_path or DEFAULT_MODEL)
        self.model = self.bundle["model"]
        self.features = self.bundle["feature_names"]
        self.background = self.bundle["background"][self.features]
        self.low, self.high = self.bundle["thresholds"]["low"], self.bundle["thresholds"]["high"]
        self.model_name = self.bundle.get("model_name", "model")

    # -- basic ----------------------------------------------------------------------------------
    def vector(self, url: str) -> pd.DataFrame:
        return pd.DataFrame([extract_features(url)], columns=self.features)

    def proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.features])[:, 1]

    def level(self, prob: float) -> str:
        return "Low" if prob < self.low else ("Medium" if prob < self.high else "High")

    # -- main API -------------------------------------------------------------------------------
    def assess(self, url: str, top_k: int = 6) -> dict:
        p = parse_url(url)
        x = self.vector(url)
        prob = float(self.proba(x)[0])

        # single-feature occlusion
        rows = pd.concat([x] * len(self.features), ignore_index=True)
        for j, name in enumerate(self.features):
            rows.loc[j, name] = self.background[name]
        impact = prob - self.proba(rows)
        impacts = pd.Series(impact, index=self.features)

        # grouped occlusion
        group_impact = {}
        for g, cols in FEATURE_GROUPS.items():
            xg = x.copy(); xg[cols] = self.background[cols].values
            group_impact[g] = float(prob - self.proba(xg)[0])

        vals = x.iloc[0]
        _, edit, closest = brand_similarity(p.label)
        extra = {"edit": edit, "closest_brand": closest, "is_official": bool(vals.get("is_official_domain", 0))}

        def pack(s: pd.Series):
            return [{"feature": n, "value": float(vals[n]), "impact": float(i), "text": describe(n, vals[n], p, extra)}
                    for n, i in s.items()]

        risk = impacts[impacts > 0.01].sort_values(ascending=False).head(top_k)
        prot = impacts[impacts < -0.01].sort_values().head(top_k)
        notes = []
        if not p.scheme_given:
            notes.append("No scheme was given; 'http://' was assumed (HTTPS feature set to 0).")
        red, green = indicators(vals, p, extra)
        level = self.level(prob)
        verdict = {"Low": "Likely legitimate", "Medium": "Suspicious - verify before trusting",
                   "High": "Likely phishing - do not enter personal or payment details"}[level]
        return {"url": url, "host": p.host, "registered_domain": p.registered, "probability": prob,
                "risk_score": round(prob * 100, 1), "risk_level": level, "verdict": verdict,
                "risk_factors": pack(risk), "protective_factors": pack(prot), "group_impact": group_impact,
                "features": vals.to_dict(), "all_impacts": impacts.sort_values(ascending=False).to_dict(),
                "closest_brand": closest, "red_flags": red, "green_flags": green, "notes": notes}
