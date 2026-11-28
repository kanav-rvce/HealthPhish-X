import sys
import warnings
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")


@pytest.fixture(scope="session")
def small_explainer():
    """Train a small RF on a reduced synthetic dataset so tests do not depend on models/ being present."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import RandomForestClassifier

    from healthphish.dataset import build_synthetic
    from healthphish.explain import RiskExplainer
    from healthphish.features import FEATURE_NAMES, extract_matrix

    df = build_synthetic(n_legit=500, n_phish_per_technique=60, seed=7)
    X = extract_matrix(df["url"])
    y = df["label"].values
    model = CalibratedClassifierCV(RandomForestClassifier(n_estimators=60, random_state=0), cv=3).fit(X, y)
    bundle = {"model": model, "feature_names": FEATURE_NAMES, "background": X[y == 0].median(),
              "thresholds": {"low": 0.35, "high": 0.65}, "model_name": "test-rf"}
    return RiskExplainer(bundle=bundle)
