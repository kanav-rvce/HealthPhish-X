# HealthPhish X — Changelog

All notable changes to the model, features, data, and evaluation are recorded here.
Numbers quoted are on the **full dataset random 80/20 split** unless stated otherwise.

---

## v2.1 — Brand-Similarity Fixes & Test Hardening
*Session: November 2026*

### Bug Fixes

#### `healthphish/features.py`
- **`_HOMOGLYPH_ALTS` + `_normalise_all()`** — The original single-pass homoglyph map
  (`"1": "l"`) failed to catch `fort1shealthcare` as a homoglyph of `fortishealthcare`
  because `1→l` normalises to `fortls`, not `fortis`. Added `_HOMOGLYPH_ALTS = {"1": ["l", "i"]}`
  and `_normalise_all()` which generates every candidate normalisation. Both
  `brand_similarity()` and `is_homoglyph_of_brand()` now check all candidates.

- **`www` stripped from subdomain similarity loop** — The per-subdomain similarity check
  now skips bare `"www"` entries, preventing a spurious 90%-scaled similarity hit on
  `www.apollohospitals.com` when `www` is processed as a subdomain label.

- **Subdomain brand-token check excludes `www`** — `sub_flat` for
  `brand_token_in_subdomain_unofficial` is now built from non-www subdomains only,
  avoiding false `brand_token_in_subdomain_unofficial=1` on `www.brand.com` portals
  that are classified as unofficial (edge case, but correctly handled).

- **`is_official` guard is explicit** — The variable previously named `official` is now
  `is_official = official and not p.has_at` and is used consistently for all downstream
  feature gates, making the `@` obfuscation guard self-documenting.

#### `healthphish/explain.py`
- **`vals` ordering bug** — `extra` dict referenced `vals` before `vals = x.iloc[0]` was
  assigned → `UnboundLocalError` in `assess()`. Fixed by moving `vals` assignment first.

- **Context-aware `describe()` text** — `brand_sim` and `brand_min_edit` now accept
  `is_official` from `extra`. On an official domain they return
  *"Domain is the official 'apollohospitals' domain (0 edits)"* instead of the misleading
  *"Closest brand domain is 0 character edit(s) away"* which implied the site was a typosquat.

- **`assess()` passes `is_official` into `extra`** — So the indicator layer and all
  `describe()` calls share the same official/unofficial determination.

#### `healthphish/keywords.py`
- **Expanded keyword lists** — Added India-specific lure vocabulary grounded in CERT-In
  advisories and UPI/Aadhaar/ABHA scheme impersonation patterns:
  - `HEALTH_KEYWORDS`: +18 terms (ABDM, CGHS, ESIS, clinical specialties)
  - `URGENCY_KEYWORDS`: +22 terms (activate, enroll, eligible, pmjayclaim, abhaid, …)
  - `SENSITIVE_KEYWORDS`: +18 terms (UPI ID, ABHA number, MPIN, net-banking, …)
  - `SUSPICIOUS_TLDS`: +10 TLDs (pw, cc, ws, digital, tech, store, app, …)
  - `SHORTENERS`: +5 entries (wa.me, m.me, tiny.one, qr.ae, clck.ru)
  - `CATEGORY_KEYWORDS`: expanded all six categories with additional domain-specific terms

### New Tests
- `tests/test_brand_domain_accuracy.py` — **156 new parametrized cases** across 8 classes:
  - `TestOfficialDomains` — 25 official variants × 4 assertions
  - `TestAtObfuscation` — 4 cases
  - `TestBrandInUnofficialDomain` — 6 cases
  - `TestGenuineTyposquats` — 12 typosquat patterns × 2 assertions
  - `TestDescribeText` — 4 describe() text assertions
  - `TestNonHealthcareLegitimate` — 6 non-healthcare URLs
  - `TestWwwNormalization` — 4 pairs × 2 assertions
  - `TestHttpVsHttps` — 4 pairs

- `tests/test_dataset.py` — **9 new tests** added to the original 5:
  - `test_all_eight_phishing_techniques_present`
  - `test_three_legit_sources_present`
  - `test_class_balance_reasonable`
  - `test_subdomain_distribution_parity` *(guards the v2 data fix)*
  - `test_technique_counts_roughly_equal`
  - `test_no_whitespace_or_empty_urls`
  - `test_url_length_bounds`
  - `test_at_obfuscation_urls_have_at_symbol`
  - `test_ip_host_urls_use_numeric_host`

**Test suite: 176 passed, 0 failed, 0 regressions.**

---

## v2 — Feature Additions, Data Fix & Evaluation
*October 2026*

### Feature Changes (`healthphish/features.py`)
- **+2 brand features**: `brand_label_match_unofficial` and `brand_near_match_unofficial`
  added after LOTO analysis showed Decision Tree and Random Forest learned
  *"exact brand label ⇒ legitimate"*, causing near-zero recall on `tld_swap` attacks.
- Total features: **44 → 46**.

### Data Fix (`healthphish/dataset.py`)
- **Subdomain distribution parity**: Legitimate URLs had subdomains (`patient.`, `portal.`,
  `www.`) at a much higher rate than phishing URLs (which had none). This gave the model a
  spurious shortcut: `num_subdomains == 0` was a top risk factor, and adding a
  `secure-login.` subdomain *lowered* risk. Fixed by sharing the legitimate subdomain
  distribution across all eight phishing generators via `_sub(rng)` which samples from
  `_LEGIT_SUBS`.
- Test `test_subdomain_distribution_parity` guards this fix.

### Evaluation Additions
- **Leave-One-Technique-Out (LOTO)**: trains without one phishing technique, tests on that
  unseen technique + held-out legitimate URLs.
- **Feature-group ablation**: General vs +Healthcare keywords vs +Brand similarity vs All.
- **Permutation importance**: global feature ranking via F1 drop under permutation.
- **Calibration curve + Brier score** before and after sigmoid calibration.

### Results (v2, Random Forest)
| Metric | Value |
|---|---|
| Random-split test F1 | 0.9985 |
| LOTO mean recall | 0.821 |
| Brier (raw → calibrated) | 0.0041 → 0.0019 |

Hardest unseen attack: typosquatting (recall 0.52). Easiest: subdomain abuse, TLD swap (≈1.0).

---

## v1 — Baseline
*October 2026 (archived in `reports/v1_baseline/`)*

- **44 features** (current 46 minus `brand_label_match_unofficial`, `brand_near_match_unofficial`).
- **No subdomain distribution fix**: phishing generators produced mostly bare domains;
  model learned `num_subdomains == 0 ⇒ phishing` as a shortcut.
- **LOTO mean recall: 0.51–0.80** — tree models failed completely on TLD-swap and
  subdomain-abuse when those were the held-out technique.
- Results archived for transparency; do not quote v1 numbers in reports.
