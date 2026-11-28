# HealthPhish X — ML-Based Phishing Risk Detection for Indian Healthcare Services

RV College of Engineering · AIML Experiential Learning 2026-27
Team: Kanav Bansal (1RV24CS119), Nihal Mouni (1RV24CS115) · Mentor: Prof. Sahana D Shejwadkar

HealthPhish X classifies healthcare-related URLs as legitimate or phishing, returns a **calibrated risk score** with
**explainable indicators**, supports **what-if analysis**, and ships with a **Streamlit GUI**. It combines general URL/domain
features with **healthcare-specific** features (healthcare keywords, domain category, similarity to known Indian healthcare
organisations) — the gap identified in the synopsis.

> **Read the "Limitations" section before quoting any number.** The data is curated + synthetic, so random-split scores
> are near-saturated. The leave-one-technique-out (LOTO) results are the more honest indicator.

## 1. Mapping to the synopsis objectives

| Synopsis objective | Where it lives |
|---|---|
| Healthcare phishing website detection | `healthphish/train.py`, `models/healthphish_model.joblib` |
| Data collection & preparation (dedupe, invalid, incomplete) | `healthphish/dataset.py` (`clean`, `load_public_csv`, generators) |
| Feature extraction (URL length, subdomains, special chars, HTTPS, keywords) | `healthphish/features.py` (46 features, 3 groups) |
| Exploratory data analysis | `reports/figures/01–04_*.png` |
| Train & compare LR / Decision Tree / KNN / Random Forest | `healthphish/train.py` → `reports/model_comparison.csv` |
| Evaluation (accuracy, precision, recall, F1, confusion matrix) | `reports/figures/05–07_*.png`, `metrics.json` |
| Interpretable risk assessment | `healthphish/explain.py` |
| What-if module | `healthphish/whatif.py` + GUI tab |
| GUI | `app.py` (Streamlit) |

## 2. Quick start

```bash
pip install -r requirements.txt
python -m healthphish.dataset            # builds data/healthphish_dataset.csv (curated + synthetic)
python -m healthphish.train              # EDA, tuning, evaluation, ablation, saves the model (~2 min)
python -m pytest -q                      # 20 tests
streamlit run app.py                     # demo GUI
```

**Adding a real public dataset** (recommended before reporting results — PhishTank / OpenPhish / Kaggle phishing-URL CSVs):

```bash
python -m healthphish.train --public-csv path/to/public.csv --url-col url --label-col status
```
Labels such as `phishing/bad/malicious/1` → phishing and `legitimate/good/benign/0` → legitimate are mapped automatically;
**check your dataset's polarity** (some use 1 = legitimate). Public rows are tagged `technique="public"` and take part in LOTO.

## 3. Project structure

```
healthphish-x/
├── app.py                     Streamlit GUI (Analyze · What-if · Batch · Results · About)
├── healthphish/
│   ├── brands.py              39 Indian healthcare organisations + official domains (extend freely)
│   ├── keywords.py            healthcare / urgency / sensitive keywords, abused TLDs, shorteners
│   ├── features.py            offline URL parsing + 46 features
│   ├── dataset.py             curated legit URLs, 8 phishing generators, public-CSV loader, cleaning
│   ├── train.py               EDA → tuning → evaluation → LOTO → ablation → calibrated final model
│   ├── explain.py             occlusion attribution, rule-based indicators, risk bands
│   └── whatif.py              URL-level scenarios + feature-level overrides
├── tests/                     20 pytest tests
├── data/                      dataset + cached features
├── models/                    healthphish_model.joblib
└── reports/                   metrics.json, CSV tables, figures/, v1_baseline/
```

## 4. Methodology

**Data.** 6,510 URLs after cleaning (52.2% phishing): legitimate = official-brand URLs (with realistic subdomains, paths,
query strings), plausible *unknown* healthcare sites, and generic legitimate sites (so "not on the allowlist" ≠ phishing);
phishing = eight attack-pattern generators — typosquat, combosquat, subdomain abuse, path abuse, TLD swap, IP host,
scam-service domains, `@` obfuscation. Every row stores its `technique`. Cleaning removes empty/invalid/whitespace URLs,
duplicates (case/trailing-slash insensitive) and label conflicts.

**Features (46, fully offline — the URL is never fetched).**
* *General (25):* lengths, dots/hyphens/digits, special chars, subdomain count, host entropy, path depth, HTTPS, IP host, `@`, port, punycode, shortener, abused/trusted TLD…
* *Healthcare keywords (11):* healthcare keywords in host/path/domain name, urgency and credential keywords, six domain-category flags (hospital, pharmacy, diagnostics, insurance, telemedicine, government).
* *Brand similarity (10):* fuzzy similarity & edit distance to known healthcare brands (homoglyph-aware), official-domain match, brand name in an unofficial host/subdomain/path, official domain embedded in subdomain/path, same/near-same brand label under an unofficial domain.

**Models.** Logistic Regression, Decision Tree, KNN, Random Forest; stratified 80/20 split; 5-fold CV grid search on F1
(training set only). The final model is chosen by **CV F1** (not test F1) and wrapped in sigmoid calibration so the
score behaves like a probability (Brier 0.0041 → 0.0019).

**Generalisation tests (beyond the synopsis).**
* **LOTO:** train without one phishing technique, test on that unseen technique plus held-out legitimate URLs.
* **Feature-group ablation:** General vs +Healthcare keywords vs +Brand similarity vs all, on both random-split and LOTO.

**Explainability.** Model-agnostic occlusion: replace a feature (or a whole feature group) with the median legitimate value
and measure the drop in risk. A rule-based "indicators detected" list gives plain-language reasons independent of the model.
Risk bands: Low < 35% ≤ Medium < 65% ≤ High.

**What-if.** 11 URL-level edits (HTTPS, drop subdomains, change TLD, correct to nearest official domain, …) and 8 feature-level
sliders. This is *sensitivity analysis* of the model, not a safety guarantee.

## 5. Results

**Random 80/20 split (1,302 test URLs)**

| Model | CV F1 | Accuracy | Precision | Recall | F1 | ROC-AUC | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9921 | 0.9931 | 0.9941 | 0.9926 | 0.9934 | 0.9993 | 4 | 5 |
| Decision Tree | 0.9895 | 0.9931 | 0.9927 | 0.9941 | 0.9934 | 0.9930 | 5 | 4 |
| KNN | 0.9903 | 0.9900 | 1.0000 | 0.9809 | 0.9903 | 0.9970 | 0 | 13 |
| **Random Forest** | **0.9954** | **0.9985** | 0.9985 | 0.9985 | **0.9985** | 0.9998 | 1 | 1 |

Final calibrated Random Forest: F1 0.9985, FPR 0.16%.

**Generalisation to an unseen attack technique (LOTO, mean over 8 techniques)**

| Model | Recall on unseen technique | FPR | F1 |
|---|---|---|---|
| Decision Tree | 0.659 | 0.011 | 0.736 |
| KNN | 0.704 | 0.002 | 0.804 |
| Logistic Regression | 0.795 | 0.004 | 0.861 |
| **Random Forest** | **0.821** | 0.004 | **0.892** |

Hardest unseen technique: **typosquatting** (recall 0.28–0.56). Easiest: subdomain abuse and TLD swap (≈0.9–1.0).
Decision Tree fails completely on unseen scam-service domains (0.00).

**Ablation — do healthcare-specific features help?** (Random Forest)

| Feature set | Random-split F1 | LOTO mean recall |
|---|---|---|
| General only | 0.9568 | 0.802 |
| + Healthcare keywords | 0.9770 | **0.886** |
| + Brand similarity | 0.9985 | 0.659 |
| All | **0.9985** | 0.821 |

**Takeaways (what the evidence does and doesn't say)**
1. Healthcare-specific features clearly help *in-distribution* (F1 0.957 → 0.9985), supporting the synopsis claim.
2. Healthcare **keywords** also help on unseen attacks; **brand-similarity** features give the biggest in-distribution gain
   but are technique-sensitive (they can over-fit to the attack patterns seen in training).
3. Top permutation-importance features: `is_official_domain`, `suspicious_tld`, `urgency_kw`, `num_hyphens_host`,
   brand-in-host/path indicators. The model leans heavily on the official-domain allowlist, so allowlist coverage matters.
4. Random Forest is best on every aggregate view, but typosquats of unseen style remain its weak spot.

## 6. Limitations (state these in your report)

* **Synthetic/curated data.** Phishing URLs come from our own generators, so in-distribution scores are optimistic and the
  features partly mirror the generators. Add real feeds (`--public-csv`) and ideally real Indian healthcare phishing reports
  (e.g. CERT-In advisories, user-reported URLs) before claiming real-world performance.
* **Offline lexical features only.** No WHOIS/domain age, DNS, TLS-certificate, page-content or reputation features.
* **Allowlist dependence.** `is_official_domain` is the strongest feature; a legitimate organisation absent from
  `brands.py` (or using an unlisted second domain) can be mis-scored. Verify `brands.py` domains before publication.
* **Single-feature occlusion** under-reports correlated features; use the grouped view and indicator list alongside it.
* **Feature-level what-if** treats features independently and can produce unrealistic combinations.
* LOTO with only 8 techniques is high-variance; treat differences of a few points as noise.
* No claim is made about emails/SMS messages (the synopsis literature focuses on emails; this system scores URLs).

## 7. Development log (kept for transparency)

1. **v1** — 44 features, first dataset. Random-split F1 ≈ 0.999 but LOTO mean recall only 0.51–0.80; tree models learned
   "exact brand label ⇒ legitimate" and failed on TLD-swap/subdomain-abuse. (`reports/v1_baseline/`)
2. **v2 features** — added `brand_label_match_unofficial` and `brand_near_match_unofficial`. Effect was *mixed*
   (DT +0.12 LOTO recall, RF ≈ flat, LR/KNN lower); no further tuning against LOTO was done, to avoid over-fitting the evaluation.
3. **v2 data fix** — the explanation module exposed a spurious shortcut: legitimate URLs carried subdomains (`patient.`, `portal.`)
   far more often than phishing, so *"0 subdomains" was a top risk factor* and adding a `secure-login.` subdomain
   *lowered* risk. Phishing generators now share the legitimate subdomain distribution. All reported numbers are from this version.
4. Test suite caught a pandas-3 `groupby.apply` bug in the public-CSV loader (fixed).

## 8. Future work
Real-world feeds and Indian-language/transliterated lures; WHOIS/TLS/content features; allowlist growth via ABDM/NHA registries;
SMS/email message scoring (NLP, per the literature review); browser-extension front end; periodic retraining pipeline.
