"""Advanced URL Security Checks for HealthPhish X.

Performs 11 structural / obfuscation-focused security checks on a URL.
Completely offline — the URL is never opened, fetched, or executed.

All checks reuse existing helpers from features.py and brands.py rather than
re-implementing URL parsing or brand matching.

Public API
----------
run_security_checks(url: str) -> SecurityReport
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from urllib.parse import unquote, urlsplit

from .brands import BRAND_TOKENS, OFFICIAL_DOMAINS, BRANDS
from .features import (
    _entropy,
    _is_ip,
    _looks_like_ip,
    _normalise_all,
    brand_similarity,
    is_homoglyph_of_brand,
    parse_url,
    split_host,
)
from .keywords import SHORTENERS, SUSPICIOUS_TLDS, TRUSTED_SUFFIXES

# ── Severity levels ────────────────────────────────────────────────────────────
INFO   = "Informational"
LOW    = "Low"
MEDIUM = "Medium"
HIGH   = "High"

SEVERITY_ORDER = {INFO: 0, LOW: 1, MEDIUM: 2, HIGH: 3}

# ── File extensions commonly abused in phishing / malware delivery ─────────────
_SUSPICIOUS_EXTS = {
    ".php", ".asp", ".aspx", ".jsp", ".cgi", ".pl", ".py",   # dynamic scripts
    ".exe", ".bat", ".cmd", ".msi", ".vbs", ".ps1", ".jar",  # executables
    ".zip", ".rar", ".gz", ".tar",                            # archives
    ".pdf", ".doc", ".docx", ".xls", ".xlsx",                 # document lures
    ".html", ".htm",                                           # local page lures
}

# Characters that are suspicious in a hostname
_HOST_SUSPICIOUS_CHARS = set("_!~`'\"[]{}\\|^")

# Threshold for "unusually long" individual labels, paths, entire URL
_MAX_NORMAL_LABEL_LEN  = 30
_MAX_NORMAL_URL_LEN    = 200
_MAX_NORMAL_PATH_DEPTH = 6
_MAX_NORMAL_SUBDOMAINS = 4

# Threshold for "excessive" percent-encoding ratio
_MAX_ENCODING_RATIO = 0.12   # >12 % of URL chars are percent-encoding triggers Medium

# Homoglyph char ranges to flag (script categories known to be used in homograph attacks)
_CONFUSABLE_SCRIPTS = re.compile(
    r"[\u0400-\u04ff"   # Cyrillic
    r"\u0370-\u03ff"    # Greek
    r"\u0600-\u06ff"    # Arabic
    r"\u0900-\u097f"    # Devanagari
    r"\u4e00-\u9fff"    # CJK
    r"\uff00-\uffef"    # Fullwidth / Halfwidth forms
    r"\u2070-\u209f"    # Superscript/subscript (look like digits)
    r"]"
)


# ── Result dataclasses ─────────────────────────────────────────────────────────

@dataclass
class CheckResult:
    check_id: str           # machine-readable identifier
    check_name: str         # human-readable name
    component: str          # URL component inspected (host, path, query, …)
    detected: bool          # True if a suspicious pattern was found
    severity: str           # INFO / Low / Medium / High  (only meaningful when detected)
    explanation: str        # plain-language description
    evidence: str           # relevant portion of the URL (empty string if not applicable)


@dataclass
class SecurityReport:
    url: str
    checks: list[CheckResult] = field(default_factory=list)

    # ── derived ──────────────────────────────────────────────────────────────
    @property
    def total_checks(self) -> int:
        return len(self.checks)

    @property
    def detected_checks(self) -> list[CheckResult]:
        return [c for c in self.checks if c.detected]

    @property
    def n_detected(self) -> int:
        return len(self.detected_checks)

    @property
    def counts_by_severity(self) -> dict[str, int]:
        out = {HIGH: 0, MEDIUM: 0, LOW: 0, INFO: 0}
        for c in self.detected_checks:
            out[c.severity] = out.get(c.severity, 0) + 1
        return out

    @property
    def highest_severity(self) -> str:
        detected = self.detected_checks
        if not detected:
            return INFO
        return max((c.severity for c in detected), key=lambda s: SEVERITY_ORDER[s])

    @property
    def structural_assessment(self) -> str:
        counts = self.counts_by_severity
        h, m, l = counts[HIGH], counts[MEDIUM], counts[LOW]
        if h >= 2:
            return "Highly suspicious structure — multiple high-severity indicators detected."
        if h == 1:
            return "Suspicious structure — at least one high-severity indicator detected."
        if m >= 2:
            return "Moderately suspicious structure — several medium-severity indicators detected."
        if m == 1 or l >= 3:
            return "Mildly suspicious structure — low-to-medium indicators present."
        if l >= 1:
            return "Mostly clean structure — minor anomaly detected."
        return "No suspicious structural patterns detected."

    @property
    def top_findings(self) -> list[CheckResult]:
        """Up to 5 detected checks sorted by severity (highest first)."""
        return sorted(
            self.detected_checks,
            key=lambda c: SEVERITY_ORDER[c.severity],
            reverse=True,
        )[:5]


# ── Individual check functions ─────────────────────────────────────────────────
# Each takes a ParsedURL and returns a CheckResult.

def check_unicode_homoglyphs(p) -> CheckResult:
    """Detect non-ASCII / confusable characters in the hostname."""
    host = p.host
    raw_host_before_strip = p.raw.split("://")[-1].split("/")[0].split("@")[-1]

    # Check for confusable Unicode scripts in the raw hostname
    confusable_chars = _CONFUSABLE_SCRIPTS.findall(raw_host_before_strip)
    # Also check if the label is a homoglyph of a known brand
    is_homoglyph = is_homoglyph_of_brand(p.label.lower()) if not p.is_ip else False

    if confusable_chars:
        scripts = sorted({unicodedata.name(c, "UNKNOWN")[:20] for c in confusable_chars})
        return CheckResult(
            check_id="unicode_homoglyph",
            check_name="Unicode / Homoglyph Detection",
            component="hostname",
            detected=True,
            severity=HIGH,
            explanation=(
                f"Hostname contains non-ASCII characters from confusable Unicode scripts "
                f"({', '.join(scripts[:3])}). These are used in IDN homograph attacks to "
                f"visually mimic legitimate domains."
            ),
            evidence=raw_host_before_strip,
        )
    if is_homoglyph:
        return CheckResult(
            check_id="unicode_homoglyph",
            check_name="Unicode / Homoglyph Detection",
            component="hostname",
            detected=True,
            severity=HIGH,
            explanation=(
                f"Domain label '{p.label}' appears to be a homoglyph imitation of a known "
                f"healthcare brand (digit/letter substitution such as 0→o, 1→l, 1→i)."
            ),
            evidence=p.label,
        )
    return CheckResult(
        check_id="unicode_homoglyph",
        check_name="Unicode / Homoglyph Detection",
        component="hostname",
        detected=False,
        severity=INFO,
        explanation="No Unicode homoglyph or confusable-character patterns detected in the hostname.",
        evidence="",
    )


def check_punycode_idn(p) -> CheckResult:
    """Detect punycode / IDN labels and decode them where possible."""
    host = p.host
    has_xn = "xn--" in host
    non_ascii_original = not p.raw.split("://")[-1].split("/")[0].split("@")[-1].isascii()

    if has_xn:
        # Try to decode each xn-- label
        decoded_parts = []
        for label in host.split("."):
            if label.startswith("xn--"):
                try:
                    decoded_parts.append(label.encode("ascii").decode("idna"))
                except (UnicodeError, UnicodeDecodeError):
                    decoded_parts.append(f"{label}(undecodable)")
            else:
                decoded_parts.append(label)
        decoded = ".".join(decoded_parts)
        sim, edit, closest = brand_similarity(decoded.split(".")[0])
        extra = ""
        if sim >= 70 and p.registered not in OFFICIAL_DOMAINS:
            extra = (
                f" Decoded form '{decoded}' is {sim:.0f}% similar to the brand "
                f"'{closest}' — possible IDN homograph impersonation."
            )
        return CheckResult(
            check_id="punycode_idn",
            check_name="Punycode / IDN Detection",
            component="hostname",
            detected=True,
            severity=HIGH if (sim >= 70 and p.registered not in OFFICIAL_DOMAINS) else MEDIUM,
            explanation=(
                f"Hostname uses punycode (internationalised domain name) encoding. "
                f"Decoded: '{decoded}'.{extra}"
            ),
            evidence=host,
        )
    if non_ascii_original:
        return CheckResult(
            check_id="punycode_idn",
            check_name="Punycode / IDN Detection",
            component="hostname",
            detected=True,
            severity=MEDIUM,
            explanation=(
                "Hostname contains non-ASCII characters without punycode encoding. "
                "Browsers may display or resolve this differently than expected."
            ),
            evidence=p.raw.split("://")[-1].split("/")[0],
        )
    return CheckResult(
        check_id="punycode_idn",
        check_name="Punycode / IDN Detection",
        component="hostname",
        detected=False,
        severity=INFO,
        explanation="No punycode or internationalized domain name encoding detected.",
        evidence="",
    )


def check_url_encoding(p) -> CheckResult:
    """Detect excessive or suspicious percent-encoding in the URL."""
    raw = p.raw
    # Count percent-encoded sequences
    encoded_seqs = re.findall(r"%[0-9a-fA-F]{2}", raw)
    n_encoded = len(encoded_seqs)
    ratio = n_encoded / max(len(raw), 1)

    # Decode and look for encoded ASCII that could disguise keywords
    decoded_path = unquote(p.path + ("?" + p.query if p.query else ""))
    # Detect null bytes, control characters
    has_null = "%00" in raw.lower()
    has_double_encoded = bool(re.search(r"%25[0-9a-fA-F]{2}", raw))  # %25 = encoded %
    # Encoded slash in path (potential path traversal)
    has_encoded_slash = "%2f" in raw.lower() and not raw.lower().startswith("data:")

    if has_null:
        return CheckResult(
            check_id="url_encoding",
            check_name="URL Encoding Analysis",
            component="path/query",
            detected=True,
            severity=HIGH,
            explanation=(
                "URL contains a null byte (%00). This is used to truncate strings in "
                "older parsers or to smuggle data past security filters."
            ),
            evidence="%00",
        )
    if has_double_encoded:
        return CheckResult(
            check_id="url_encoding",
            check_name="URL Encoding Analysis",
            component="path/query",
            detected=True,
            severity=HIGH,
            explanation=(
                "URL contains double-encoded characters (%25XX). Double encoding is used "
                "to bypass input validation and security filters."
            ),
            evidence=re.search(r"%25[0-9a-fA-F]{2}", raw).group(0),
        )
    if ratio > _MAX_ENCODING_RATIO and n_encoded > 5:
        return CheckResult(
            check_id="url_encoding",
            check_name="URL Encoding Analysis",
            component="path/query",
            detected=True,
            severity=MEDIUM,
            explanation=(
                f"URL contains {n_encoded} percent-encoded sequences "
                f"({ratio:.0%} of total length). Excessive encoding can obscure the real "
                f"destination and is used to evade content filters."
            ),
            evidence=", ".join(encoded_seqs[:6]) + ("…" if n_encoded > 6 else ""),
        )
    if has_encoded_slash:
        return CheckResult(
            check_id="url_encoding",
            check_name="URL Encoding Analysis",
            component="path",
            detected=True,
            severity=LOW,
            explanation=(
                "URL contains an encoded forward-slash (%2F) in the path. This can "
                "disguise the actual path structure and indicate path traversal attempts."
            ),
            evidence="%2F",
        )
    if n_encoded > 0:
        return CheckResult(
            check_id="url_encoding",
            check_name="URL Encoding Analysis",
            component="path/query",
            detected=True,
            severity=INFO,
            explanation=(
                f"URL contains {n_encoded} percent-encoded sequence(s). "
                "A small amount of encoding is normal for query parameters and path segments."
            ),
            evidence=", ".join(encoded_seqs[:3]),
        )
    return CheckResult(
        check_id="url_encoding",
        check_name="URL Encoding Analysis",
        component="path/query",
        detected=False,
        severity=INFO,
        explanation="No percent-encoding detected in the URL.",
        evidence="",
    )


def check_misleading_subdomain(p) -> CheckResult:
    """Detect healthcare brand names in subdomains of unofficial domains."""
    if p.is_ip:
        return CheckResult(
            check_id="misleading_subdomain",
            check_name="Misleading Subdomain Detection",
            component="subdomain",
            detected=False,
            severity=INFO,
            explanation="URL uses an IP address; subdomain brand analysis is not applicable.",
            evidence="",
        )

    sub = p.subdomain.lower()
    is_official = p.registered in OFFICIAL_DOMAINS

    if not sub or is_official:
        return CheckResult(
            check_id="misleading_subdomain",
            check_name="Misleading Subdomain Detection",
            component="subdomain",
            detected=False,
            severity=INFO,
            explanation=(
                "No misleading brand placement detected in subdomains."
                if not is_official else
                "Domain is official; subdomain usage is expected."
            ),
            evidence="",
        )

    # Check if any subdomain label is a brand token or similar to a brand
    sub_labels = [s for s in sub.split(".") if s and s != "www"]
    hit_labels = []
    for sl in sub_labels:
        sl_flat = sl.replace("-", "")
        if any(t in sl_flat for t in BRAND_TOKENS):
            hit_labels.append(sl)
        else:
            sim, edit, closest = brand_similarity(sl)
            if sim >= 75:
                hit_labels.append(f"{sl}(≈{closest})")

    # Also check if the full official domain appears as a subdomain label
    official_in_sub = any(d in sub for d in OFFICIAL_DOMAINS)

    if official_in_sub:
        return CheckResult(
            check_id="misleading_subdomain",
            check_name="Misleading Subdomain Detection",
            component="subdomain",
            detected=True,
            severity=HIGH,
            explanation=(
                f"An official healthcare domain name is used as a subdomain of the "
                f"unrelated registered domain '{p.registered}'. Browsers display the "
                f"full host, not just the registered domain, which deceives users."
            ),
            evidence=sub,
        )
    if hit_labels:
        return CheckResult(
            check_id="misleading_subdomain",
            check_name="Misleading Subdomain Detection",
            component="subdomain",
            detected=True,
            severity=HIGH,
            explanation=(
                f"Subdomain(s) contain known healthcare brand name(s): "
                f"{', '.join(hit_labels)}. The real registered domain is '{p.registered}', "
                f"which is not the official brand domain."
            ),
            evidence=sub,
        )
    return CheckResult(
        check_id="misleading_subdomain",
        check_name="Misleading Subdomain Detection",
        component="subdomain",
        detected=False,
        severity=INFO,
        explanation="No healthcare brand names detected in subdomain labels.",
        evidence="",
    )


def check_nested_subdomains(p) -> CheckResult:
    """Detect unusually deep or suspicious subdomain structures."""
    if p.is_ip:
        return CheckResult(
            check_id="nested_subdomains",
            check_name="Nested Subdomain Analysis",
            component="subdomain",
            detected=False,
            severity=INFO,
            explanation="IP address host; subdomain analysis not applicable.",
            evidence="",
        )

    sub = p.subdomain
    sub_labels = [s for s in sub.split(".") if s and s != "www"] if sub else []
    n = len(sub_labels)

    if n >= 5:
        return CheckResult(
            check_id="nested_subdomains",
            check_name="Nested Subdomain Analysis",
            component="subdomain",
            detected=True,
            severity=HIGH,
            explanation=(
                f"URL has {n} non-www subdomain levels. Deeply nested subdomain "
                f"structures are used in phishing to embed legitimate-looking labels "
                f"and confuse users reading the address bar."
            ),
            evidence=p.host,
        )
    if n >= 3:
        return CheckResult(
            check_id="nested_subdomains",
            check_name="Nested Subdomain Analysis",
            component="subdomain",
            detected=True,
            severity=MEDIUM,
            explanation=(
                f"URL has {n} non-www subdomain levels, which is above average. "
                f"Complex subdomain chains are sometimes used to bury the real registered domain."
            ),
            evidence=p.host,
        )
    if n >= _MAX_NORMAL_SUBDOMAINS:
        return CheckResult(
            check_id="nested_subdomains",
            check_name="Nested Subdomain Analysis",
            component="subdomain",
            detected=True,
            severity=LOW,
            explanation=f"URL has {n} subdomain levels — slightly above typical usage.",
            evidence=p.host,
        )
    return CheckResult(
        check_id="nested_subdomains",
        check_name="Nested Subdomain Analysis",
        component="subdomain",
        detected=False,
        severity=INFO,
        explanation=f"Subdomain depth ({n} level(s)) is within normal range.",
        evidence="",
    )


def check_ip_host(p) -> CheckResult:
    """Detect URLs that use an IP address instead of a domain name."""
    if not p.is_ip:
        return CheckResult(
            check_id="ip_host",
            check_name="IP-Based URL Detection",
            component="host",
            detected=False,
            severity=INFO,
            explanation="Host is a domain name, not a raw IP address.",
            evidence="",
        )

    # Distinguish IPv6, valid IPv4, invalid-octet IPv4
    host = p.host
    import ipaddress
    is_ipv6 = host.startswith("[") or ":" in host
    try:
        addr = ipaddress.ip_address(host.strip("[]"))
        is_private = addr.is_private or addr.is_loopback or addr.is_link_local
        addr_type = "IPv6" if is_ipv6 else "private IPv4" if is_private else "public IPv4"
    except ValueError:
        addr_type = "invalid/out-of-range IP"
        is_private = False

    return CheckResult(
        check_id="ip_host",
        check_name="IP-Based URL Detection",
        component="host",
        detected=True,
        severity=HIGH,
        explanation=(
            f"Host is a raw {addr_type} address ({host}). Legitimate healthcare portals "
            f"use registered domain names, not IP addresses. IP-based URLs hide the true "
            f"operator and are a strong phishing indicator."
        ),
        evidence=host,
    )


def check_suspicious_port(p) -> CheckResult:
    """Detect unusual, non-standard, or invalid port numbers."""
    port = p.port

    # No port at all
    if port is None:
        return CheckResult(
            check_id="suspicious_port",
            check_name="Suspicious Port Detection",
            component="port",
            detected=False,
            severity=INFO,
            explanation="No port specified; standard port for the scheme is implied.",
            evidence="",
        )
    # Standard ports 80/443 — not flagged
    if port in (80, 443):
        return CheckResult(
            check_id="suspicious_port",
            check_name="Suspicious Port Detection",
            component="port",
            detected=False,
            severity=INFO,
            explanation=f"Port {port} is the standard port for this scheme.",
            evidence="",
        )
    # Sentinel -1 = present but out-of-range / non-numeric
    if port == -1:
        # Try to extract what the port string actually was from the raw URL
        raw = p.raw
        m = re.search(r":([^/?\s#@\[\]]+)(?:[/?\s#]|$)", raw.split("://", 1)[-1])
        raw_port = m.group(1) if m else "unknown"
        return CheckResult(
            check_id="suspicious_port",
            check_name="Suspicious Port Detection",
            component="port",
            detected=True,
            severity=HIGH,
            explanation=(
                f"Port '{raw_port}' is syntactically invalid (non-numeric, negative, or "
                f"exceeds the valid range 0-65535). This is a structural anomaly that "
                f"should never appear in a legitimate URL."
            ),
            evidence=f":{raw_port}",
        )
    # Port 0 — reserved
    if port == 0:
        return CheckResult(
            check_id="suspicious_port",
            check_name="Suspicious Port Detection",
            component="port",
            detected=True,
            severity=HIGH,
            explanation="Port 0 is reserved and should never appear in a web URL.",
            evidence=":0",
        )
    # Common alternate / development ports
    alternate_http = {8080, 8443, 8000, 8888, 3000, 3001, 5000, 4443}
    if port in alternate_http:
        return CheckResult(
            check_id="suspicious_port",
            check_name="Suspicious Port Detection",
            component="port",
            detected=True,
            severity=MEDIUM,
            explanation=(
                f"Non-standard port {port} is in use. This port is often associated with "
                f"development or proxy servers and is unusual for a production healthcare site."
            ),
            evidence=f":{port}",
        )
    return CheckResult(
        check_id="suspicious_port",
        check_name="Suspicious Port Detection",
        component="port",
        detected=True,
        severity=MEDIUM,
        explanation=(
            f"Non-standard port {port} is in use. Legitimate healthcare sites do not "
            f"typically require custom ports."
        ),
        evidence=f":{port}",
    )


def check_special_characters(p) -> CheckResult:
    """Detect suspicious special-character usage (@, multiple dots, double slashes, etc.)."""
    findings: list[tuple[str, str, str]] = []  # (severity, desc, evidence)

    # @ in user-info (already parsed by parse_url)
    if p.has_at:
        findings.append((
            HIGH,
            "Contains '@' in the authority. Browsers ignore everything before '@', so "
            "'legitimate.com@evil.top/x' actually goes to evil.top — a classic obfuscation trick.",
            p.raw.split("://", 1)[-1].split("/")[0],
        ))

    # Double slash in path
    if "//" in p.path:
        findings.append((
            MEDIUM,
            "Double slash '//' appears in the path. Some servers treat this as a redirect "
            "to an absolute URL, potentially sending the user to an unintended destination.",
            "//",
        ))

    # Suspicious chars in hostname
    host = p.host
    sus_in_host = [c for c in host if c in _HOST_SUSPICIOUS_CHARS]
    if sus_in_host:
        findings.append((
            MEDIUM,
            f"Hostname contains unusual characters ({', '.join(sorted(set(sus_in_host)))}) "
            f"that are not valid in a standard domain name.",
            "".join(sorted(set(sus_in_host))),
        ))

    # Excessive hyphens in hostname
    if host.count("-") >= 4:
        findings.append((
            LOW,
            f"Hostname contains {host.count('-')} hyphens. Legitimate domain names rarely "
            f"have this many hyphens; excessive hyphens are typical of generated phishing domains.",
            host,
        ))

    # Excessive dots
    total_dots = p.raw.count(".")
    if total_dots >= 8:
        findings.append((
            MEDIUM,
            f"URL contains {total_dots} dots. An unusually high dot count suggests deeply "
            f"nested subdomains or obfuscated structure.",
            f"{total_dots} dots",
        ))

    if not findings:
        return CheckResult(
            check_id="special_chars",
            check_name="Special Character Analysis",
            component="full URL",
            detected=False,
            severity=INFO,
            explanation="No suspicious special-character patterns detected.",
            evidence="",
        )

    # Return the highest-severity finding
    severity_rank = {HIGH: 3, MEDIUM: 2, LOW: 1, INFO: 0}
    top = max(findings, key=lambda x: severity_rank[x[0]])
    return CheckResult(
        check_id="special_chars",
        check_name="Special Character Analysis",
        component="full URL",
        detected=True,
        severity=top[0],
        explanation=top[1],
        evidence=top[2],
    )


def check_brand_in_path_query(p) -> CheckResult:
    """Detect official healthcare brand names in the path or query string of an unofficial domain."""
    is_official = p.registered in OFFICIAL_DOMAINS
    if is_official:
        return CheckResult(
            check_id="brand_in_path_query",
            check_name="Misleading Brand Placement",
            component="path/query",
            detected=False,
            severity=INFO,
            explanation="Domain is official; brand name in path/query is expected.",
            evidence="",
        )

    path_q = (p.path + ("?" + p.query if p.query else "")).lower()
    path_flat = path_q.replace("-", "").replace("/", "").replace(".", "").replace("_", "")

    # Check brand tokens in path/query
    found_tokens = [t for t in BRAND_TOKENS if t in path_flat and len(t) >= 4]
    # Check full official domains embedded in path/query
    found_domains = [d for d in OFFICIAL_DOMAINS if d in path_q]

    if found_domains:
        return CheckResult(
            check_id="brand_in_path_query",
            check_name="Misleading Brand Placement",
            component="path/query",
            detected=True,
            severity=HIGH,
            explanation=(
                f"Official healthcare domain(s) {found_domains[:2]} appear in the URL "
                f"path/query of an unregistered domain. This technique embeds a trusted "
                f"name in the path to look legitimate while the actual domain is malicious."
            ),
            evidence=", ".join(found_domains[:2]),
        )
    if found_tokens:
        return CheckResult(
            check_id="brand_in_path_query",
            check_name="Misleading Brand Placement",
            component="path/query",
            detected=True,
            severity=MEDIUM,
            explanation=(
                f"Healthcare brand token(s) ({', '.join(found_tokens[:3])}) found in "
                f"the URL path/query of the unofficial domain '{p.registered}'. "
                f"The path may be crafted to look like a branded page."
            ),
            evidence=", ".join(found_tokens[:3]),
        )
    return CheckResult(
        check_id="brand_in_path_query",
        check_name="Misleading Brand Placement",
        component="path/query",
        detected=False,
        severity=INFO,
        explanation="No healthcare brand names detected in the URL path or query string.",
        evidence="",
    )


def check_suspicious_file_extension(p) -> CheckResult:
    """Detect unusual or suspicious file extensions at the end of the URL path."""
    path = p.path.lower().split("?")[0]  # ignore query string
    # Get the last segment's extension
    last_seg = path.rstrip("/").rsplit("/", 1)[-1] if "/" in path else path
    dot_idx = last_seg.rfind(".")
    ext = last_seg[dot_idx:] if dot_idx >= 0 else ""

    if not ext:
        return CheckResult(
            check_id="file_extension",
            check_name="Suspicious File Extension Detection",
            component="path",
            detected=False,
            severity=INFO,
            explanation="No file extension detected in the URL path.",
            evidence="",
        )

    # High-risk: executables and scripts
    high_risk = {".exe", ".bat", ".cmd", ".msi", ".vbs", ".ps1", ".jar", ".php",
                 ".asp", ".aspx", ".jsp", ".cgi", ".pl"}
    medium_risk = {".zip", ".rar", ".gz", ".tar", ".html", ".htm", ".pdf",
                   ".doc", ".docx", ".xls", ".xlsx"}

    if ext in high_risk:
        return CheckResult(
            check_id="file_extension",
            check_name="Suspicious File Extension Detection",
            component="path",
            detected=True,
            severity=HIGH,
            explanation=(
                f"URL path ends with '{ext}', which is associated with executable code or "
                f"server-side scripts. Healthcare portals do not typically deliver files "
                f"of this type through direct URL access."
            ),
            evidence=last_seg,
        )
    if ext in medium_risk:
        return CheckResult(
            check_id="file_extension",
            check_name="Suspicious File Extension Detection",
            component="path",
            detected=True,
            severity=MEDIUM,
            explanation=(
                f"URL path ends with '{ext}'. While document or archive files can be "
                f"legitimate, they are also commonly used as phishing lure attachments."
            ),
            evidence=last_seg,
        )
    # Unusual extension (not in common web extensions)
    common_ok = {".js", ".css", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico",
                 ".xml", ".json", ".txt", ".csv", ".webp", ".woff", ".woff2"}
    if ext not in common_ok:
        return CheckResult(
            check_id="file_extension",
            check_name="Suspicious File Extension Detection",
            component="path",
            detected=True,
            severity=LOW,
            explanation=(
                f"URL path ends with the uncommon extension '{ext}'. "
                f"This is worth noting but may be legitimate for this application."
            ),
            evidence=last_seg,
        )
    return CheckResult(
        check_id="file_extension",
        check_name="Suspicious File Extension Detection",
        component="path",
        detected=False,
        severity=INFO,
        explanation=f"File extension '{ext}' is a common web extension.",
        evidence="",
    )


def check_url_structure_anomalies(p) -> CheckResult:
    """Detect unusually long URLs, excessive path depth, and structural anomalies."""
    raw = p.raw
    url_len  = len(raw)
    path_depth = len([s for s in p.path.split("/") if s])
    query_params = len([q for q in p.query.split("&") if q]) if p.query else 0
    label_lens = [len(lbl) for lbl in p.host.split(".") if lbl]
    max_label  = max(label_lens) if label_lens else 0

    # Excessively long URL
    if url_len > 500:
        return CheckResult(
            check_id="url_structure",
            check_name="URL Structure Anomalies",
            component="full URL",
            detected=True,
            severity=HIGH if url_len > 1000 else MEDIUM,
            explanation=(
                f"URL is {url_len} characters long. Extremely long URLs are a common "
                f"obfuscation technique used to hide the true destination and overwhelm "
                f"visual inspection."
            ),
            evidence=f"{url_len} chars",
        )

    # Excessive path depth
    if path_depth > _MAX_NORMAL_PATH_DEPTH:
        return CheckResult(
            check_id="url_structure",
            check_name="URL Structure Anomalies",
            component="path",
            detected=True,
            severity=MEDIUM,
            explanation=(
                f"URL has {path_depth} path segments (depth > {_MAX_NORMAL_PATH_DEPTH}). "
                f"Deep path nesting is sometimes used to bury suspicious filenames or "
                f"to imitate a legitimate site's URL structure."
            ),
            evidence=p.path,
        )

    # Very long individual label
    if max_label > _MAX_NORMAL_LABEL_LEN:
        return CheckResult(
            check_id="url_structure",
            check_name="URL Structure Anomalies",
            component="hostname",
            detected=True,
            severity=MEDIUM,
            explanation=(
                f"Longest hostname label is {max_label} characters. "
                f"Unusually long labels can indicate algorithmically generated domains "
                f"or attempts to pad the hostname."
            ),
            evidence=p.host,
        )

    # Repeated path separators or weird combinations
    if "/./" in p.path or "/../" in p.path:
        return CheckResult(
            check_id="url_structure",
            check_name="URL Structure Anomalies",
            component="path",
            detected=True,
            severity=MEDIUM,
            explanation=(
                "Path contains directory traversal sequences ('./' or '../'). "
                "These can indicate a path traversal attack or attempt to access "
                "files outside the intended web root."
            ),
            evidence=p.path,
        )

    # Moderate URL length
    if url_len > _MAX_NORMAL_URL_LEN:
        return CheckResult(
            check_id="url_structure",
            check_name="URL Structure Anomalies",
            component="full URL",
            detected=True,
            severity=LOW,
            explanation=(
                f"URL is {url_len} characters long, which is above average. "
                f"While not conclusive, longer URLs sometimes indicate tracking "
                f"parameters or obfuscation."
            ),
            evidence=f"{url_len} chars",
        )

    return CheckResult(
        check_id="url_structure",
        check_name="URL Structure Anomalies",
        component="full URL",
        detected=False,
        severity=INFO,
        explanation="URL structure is within normal parameters.",
        evidence="",
    )


# ── Main entry point ───────────────────────────────────────────────────────────

def run_security_checks(url: str) -> SecurityReport:
    """Run all 11 security checks on a URL and return a SecurityReport.

    The URL is never opened, fetched or executed. All analysis is purely lexical.

    Parameters
    ----------
    url : str
        Raw URL string. An empty or whitespace-only string is accepted and will
        produce a report with all checks set to INFO/not-detected.

    Returns
    -------
    SecurityReport
        Contains one CheckResult per check plus derived summary properties.
    """
    p = parse_url(url)

    checks = [
        check_unicode_homoglyphs(p),
        check_punycode_idn(p),
        check_url_encoding(p),
        check_misleading_subdomain(p),
        check_nested_subdomains(p),
        check_ip_host(p),
        check_suspicious_port(p),
        check_special_characters(p),
        check_brand_in_path_query(p),
        check_suspicious_file_extension(p),
        check_url_structure_anomalies(p),
    ]

    return SecurityReport(url=url, checks=checks)
