from healthphish.whatif import SCENARIOS, whatif_features, whatif_scenarios


def test_risk_ordering(small_explainer):
    good = small_explainer.assess("https://www.apollohospitals.com/doctors")
    bad = small_explainer.assess("http://apollohospitals.com.verify-login.top/otp")
    assert bad["probability"] > 0.8 > 0.2 > good["probability"]
    assert bad["risk_level"] == "High" and good["risk_level"] == "Low"


def test_assessment_structure(small_explainer):
    a = small_explainer.assess("http://apoll0hospitals.com/login")
    assert 0 <= a["probability"] <= 1
    assert set(a["group_impact"]) == {"General URL/domain", "Healthcare keywords", "Brand similarity"}
    assert a["red_flags"] and all("text" in r for r in a["red_flags"])
    assert any("apollohospitals" in r["text"] for r in a["red_flags"])


def test_missing_scheme_noted(small_explainer):
    a = small_explainer.assess("apollohospitals.com")
    assert any("scheme" in n for n in a["notes"])


def test_whatif_fix_to_official_lowers_risk(small_explainer):
    df = whatif_scenarios(small_explainer, "http://medantta.org/login")
    fix = df[df.scenario.str.contains("closest official")]
    assert len(fix) == 1 and fix.iloc[0]["delta"] < -0.5


def test_whatif_scenarios_skip_inapplicable(small_explainer):
    df = whatif_scenarios(small_explainer, "https://www.apollohospitals.com")
    assert "Switch to HTTPS" not in df.scenario.tolist()  # already https
    assert df.iloc[0].scenario == "Original URL"
    assert set(SCENARIOS)  # registry non-empty


def test_whatif_features_and_validation(small_explainer):
    r = whatif_features(small_explainer, "http://medantta.org/login", {"is_official_domain": 1, "brand_min_edit": 0})
    assert {"base_risk", "new_risk", "delta", "level"} <= set(r)
    import pytest
    with pytest.raises(KeyError):
        whatif_features(small_explainer, "http://a.com", {"nope": 1})
