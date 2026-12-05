# HealthPhish X

**Explainable, offline phishing detection for Indian healthcare links, emails and messages.**

![Python](https://img.shields.io/badge/Python-3.11--3.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white)

Healthcare phishing imitates hospitals, pharmacies, insurers and government health schemes to steal payment details and identity numbers. HealthPhish X is a machine learning prototype built around one rule:

> A risk score is only useful if the user can see why it was given.

Every URL is scored from its text alone, so a suspicious link is never opened or fetched.

**Contents:** [Problem](#the-problem) · [Highlights](#highlights) · [Architecture](#architecture) · [Model design](#model-design) · [Results](#results) · [Features](#features) · [Setup](#getting-started) · [Testing](#running-tests) · [Limitations](#scope-and-limitations)

![A link disguised as a hospital domain, scored as high risk with reasons listed](docs/screenshots/analyze.png)

## The problem

A general phishing filter does not know which healthcare organisations are genuine or how they are imitated.

| Threat | Example | HealthPhish X's response |
|---|---|---|
| Look-alike domain | `apoll0hospitals.com` | Fuzzy and homoglyph-aware matching against 39 healthcare organisations |
| Real domain used as bait | `fortishealthcare.com.verify-login.top` | Detects official domains placed in a subdomain or path |
| Hidden destination | `hdfcergo.com@secure-update-center.xyz` | Treats everything before `@` as untrusted |
| Fake government scheme | Free health card, KYC update links | Healthcare, urgency and credential keyword features |
| Scam SMS or WhatsApp text | "Your policy is expiring, renew now" | Phrase, sender ID and brand impersonation checks |
| A score nobody can explain | "99% risk", with no reason | Plain-language flags, feature attribution and what-if analysis |

## Highlights

- **Domain-aware features.** 46 offline features, including 21 for healthcare keywords and brand similarity.
- **Compared, then calibrated.** Logistic Regression, Decision Tree, KNN and Random Forest are tuned by cross-validation. The final Random Forest is sigmoid-calibrated.
- **Tested against unseen attacks.** Each phishing technique is held out of training in turn, which is harder than a random split.
- **Explainable.** Occlusion attribution shows what moved the score, and a separate rule layer states the reasons in plain language.
- **Two independent views.** 11 rule-based security checks can be compared with the model's prediction.
- **Offline.** No network calls: links and message text are analysed locally.

## By the numbers

| Area | Details |
|---|---|
| Dataset | 6,510 URLs after cleaning, 52.2% phishing, 8 phishing techniques |
| Features | 25 URL and domain · 11 healthcare keyword · 10 brand similarity |
| Models | 4 compared with 5-fold cross-validated grid search |
| Held-out test | 99.8% F1 on 1,302 URLs (synthetic data, see [Results](#results)) |
| Unseen techniques | 84.0% mean recall |
| Tests | 793 pytest cases |
| Inputs | Single URL, URL batch, email (text or `.eml`), SMS, WhatsApp |

## Architecture

```mermaid
flowchart LR
    UI["Streamlit app"] --> PARSE["Parsers<br/>URL · email · message"]
    PARSE --> FEAT["46 URL features"]
    FEAT --> MODEL["Calibrated<br/>Random Forest"]
    PARSE --> TEXT["Keyword, phrase<br/>and sender checks"]
    PARSE --> RULES["11 security checks"]
    MODEL --> OUT["Risk score<br/>and explanations"]
    TEXT --> OUT
    RULES --> REPORT["Structural report"]
```

### How a message is scored

1. Links are extracted from the message.
2. Each link is turned into 46 features and scored by the model.
3. The text is checked for urgency, payment, verification and credential language.
4. The sender and any healthcare brand names are checked for impersonation.
5. The signals are combined into one score using fixed weights:

| Input | Link risk | Text signals | Sender |
|---|---|---|---|
| SMS / WhatsApp | 50% | 35% | 15% |
| Email | 50% | 25% | 25% |

Scores below 35% are **Low**, from 35% to below 65% **Medium**, and 65% or more **High**.

## Model design

### Training pipeline

```mermaid
flowchart LR
    A["Collect and<br/>generate URLs"] --> B["Clean and<br/>deduplicate"]
    B --> C["Extract<br/>features"]
    C --> D["80/20<br/>stratified split"]
    D --> E["Grid search<br/>4 models"]
    E --> F["Select by<br/>CV F1"]
    F --> G["Calibrate<br/>and save"]
```

- **Data.** Legitimate URLs cover official healthcare domains, plausible unknown clinics and general websites, so "not on the list" does not simply mean phishing.
- **Phishing techniques.** Typosquatting, combosquatting, subdomain abuse, path abuse, TLD swap, IP host, scam service domains and `@` obfuscation.
- **Selection.** The model is chosen on cross-validation F1, not on test performance.
- **Calibration.** Sigmoid calibration lowers the Brier score from 0.0044 to 0.0022.

### Explainability

| Method | Answers |
|---|---|
| Occlusion attribution | Which features, and which feature groups, raised or lowered the risk? |
| Rule-based indicators | What looks wrong, in plain language? |
| What-if analysis | How would the score change if the URL or a feature were different? |

## Results

> The dataset is curated and **synthetic**. These figures show how the methods compare, not how the system would perform on real traffic.

**Held-out test set** (calibrated Random Forest, 1,302 URLs)

| Accuracy | Precision | Recall | F1 | ROC-AUC | False positives | False negatives |
|---|---|---|---|---|---|---|
| 99.77% | 99.71% | 99.85% | 99.78% | 0.9998 | 2 | 1 |

**Unseen attack technique** (leave-one-technique-out, mean of 8 runs)

| Model | Recall | False-positive rate | F1 |
|---|---|---|---|
| **Random Forest** | **84.0%** | 0.40% | **0.903** |
| Logistic Regression | 77.7% | 0.42% | 0.843 |
| Decision Tree | 74.5% | 0.98% | 0.833 |
| KNN | 70.4% | 0.16% | 0.803 |

**Do healthcare-specific features help?** (Random Forest)

| Feature set | Test F1 | Unseen-technique recall |
|---|---|---|
| General only | 0.958 | 78.8% |
| General + healthcare keywords | 0.983 | **89.6%** |
| General + brand similarity | 0.997 | 68.0% |
| All features | **0.998** | 84.0% |

Healthcare features improve the test score. Keyword features also help on unseen attacks, while brand similarity features generalise less well. Unseen typosquats are the Random Forest's weakest case, at 52.9% recall.

### Problems found and fixed through testing

- **A shortcut in the data:** legitimate URLs had subdomains far more often than generated phishing URLs, so adding `secure-login.` *lowered* the risk. The generators now share one subdomain distribution, and a test guards it.
- **A missed look-alike:** `fort1s` was not matched to `fortis`, because `1` was only read as `l`. Both readings are now checked.
- **A misleading explanation:** official domains were described as being "0 edits" from a brand, which read like a typosquat warning.
- **A crash on fresh installs:** newer pandas releases removed a method used by the results page.

## Features

| Tool | What it does |
|---|---|
| **Analyze URL** | Risk score with red flags, reassuring signals and attribution |
| **What-if** | 11 URL edits and feature-level controls to test sensitivity |
| **Batch Scan** | Up to 2,000 pasted or CSV-uploaded URLs, with CSV export |
| **Email Analyzer** | Sender, wording and link analysis for pasted or `.eml` email |
| **Message Analyzer** | SMS and WhatsApp analysis with a JSON report |
| **Advanced Security** | Rule-based structural checks with a JSON report |
| **Model Results** | Metrics, generalisation tables and figures |

The 11 security checks cover homoglyphs, punycode, URL encoding, misleading and nested subdomains, IP hosts, ports, special characters, brand placement, file extensions and structural anomalies.

## Tech stack

| Layer | Technologies |
|---|---|
| Machine learning | scikit-learn (Random Forest, Logistic Regression, Decision Tree, KNN, calibration) |
| Data | pandas, NumPy |
| Matching | RapidFuzz, Levenshtein distance |
| Interface | Streamlit |
| Visualisation | Matplotlib, Seaborn |
| Testing | pytest |

## Screenshots

**Message Analyzer:** an insurance renewal scam, with each warning explained.

![Message analyzer](docs/screenshots/message.png)

<details>
<summary><b>Advanced security checks</b></summary>

![Advanced security checks](docs/screenshots/security.png)
</details>

<details>
<summary><b>Recall on each unseen attack technique</b></summary>

![Leave-one-technique-out recall](reports/figures/08_loto_recall.png)
</details>

<details>
<summary><b>Confusion matrices and ROC curves</b></summary>

![Confusion matrices](reports/figures/05_confusion_matrices.png)
![ROC curves](reports/figures/06_roc_curves.png)
</details>

## Getting started

**Prerequisites:** Python 3.11 to 3.14. A trained model is included, so no training is needed.

```bash
git clone https://github.com/kanav-rvce/Health-Phish-X.git
cd Health-Phish-X

python3 -m venv .venv
source .venv/bin/activate        # Windows: py -m venv .venv  then  .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py             # http://localhost:8501
```

The app includes sample URLs and messages, so you can try it without writing your own.

<details>
<summary><b>Retraining and using your own data</b></summary>

```bash
python -m healthphish.dataset    # rebuild the dataset
python -m healthphish.train      # retrain; overwrites the model and reports
```

To include a public dataset, for example from PhishTank, OpenPhish or Kaggle:

```bash
python -m healthphish.train --public-csv path/to/data.csv --url-col url --label-col status
```

Check the label polarity first: `1`, `phishing` and `malicious` are read as phishing.
</details>

<details>
<summary><b>Troubleshooting</b></summary>

| Problem | Fix |
|---|---|
| `No matching distribution found for scikit-learn==1.8.0` | Your Python is outside 3.11 to 3.14. Check with `python3 --version`. |
| `streamlit: command not found` | Activate the virtual environment, or run `python -m streamlit run app.py`. |
| Nothing opens with `python app.py` | Use `streamlit run app.py`. |
</details>

## Running tests

| Suite | Tests | Covers |
|---|---|---|
| URL robustness | 248 | Unusual, malformed and edge-case URLs |
| Brand and domain accuracy | 156 | Official domains, typosquats and obfuscation |
| URL security | 143 | The rule-based checks |
| Message analyzer | 143 | SMS and WhatsApp analysis |
| Email analyzer | 74 | Parsing, sender analysis and scoring |
| Data, features and explanations | 29 | Dataset rules, feature extraction and what-if |

```bash
python -m pytest -q              # about 2 minutes
```

## Project structure

```
app.py          Streamlit app
pages/          Email Analyzer page
healthphish/    Features, training, explanations and analyzers
tests/          pytest suites
data/           Dataset and cached features
models/         Trained model
reports/        Metrics, tables and figures
docs/           Screenshots
```

## Documentation

[Changelog](CHANGELOG.md) · [Metrics](reports/metrics.json) · [Model comparison](reports/model_comparison.csv) · [Figures](reports/figures/) · [Baseline results](reports/v1_baseline/)

## Scope and limitations

This is an academic prototype using synthetic data, not a certified security product.

- **Phishing samples are generated** by the project itself, so features partly mirror how the data was made.
- **Analysis is lexical only.** No domain age, DNS, TLS certificate, page content or reputation data is used.
- **The official-domain list matters.** An organisation missing from it can be mis-scored.
- **Email and message weights are hand-set,** not trained or benchmarked.
- **A low score is not a guarantee** that a link is safe.

## Future work

Real phishing feeds and reported Indian healthcare scams, Indian-language and transliterated lures, domain age and TLS features, page content analysis, and a browser extension.
