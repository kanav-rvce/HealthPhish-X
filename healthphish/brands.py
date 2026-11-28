"""Reference list of Indian healthcare organisations used for brand-similarity features.

Each entry: display name, official registered domain, category, and distinctive
brand tokens that should not appear in a *non-official* domain.

NOTE: Domains are the organisations' commonly known primary domains. Verify them
against official sources before publishing results; the list is easy to extend.
"""
from __future__ import annotations

BRANDS = [
    # ---- Hospitals ----
    {"name": "Apollo Hospitals", "domain": "apollohospitals.com", "category": "hospital", "tokens": ["apollo"]},
    {"name": "Fortis Healthcare", "domain": "fortishealthcare.com", "category": "hospital", "tokens": ["fortis"]},
    {"name": "Max Healthcare", "domain": "maxhealthcare.in", "category": "hospital", "tokens": ["maxhealth", "maxhospital"]},
    {"name": "Manipal Hospitals", "domain": "manipalhospitals.com", "category": "hospital", "tokens": ["manipal"]},
    {"name": "Narayana Health", "domain": "narayanahealth.org", "category": "hospital", "tokens": ["narayana"]},
    {"name": "AIIMS", "domain": "aiims.edu", "category": "hospital", "tokens": ["aiims"]},
    {"name": "Medanta", "domain": "medanta.org", "category": "hospital", "tokens": ["medanta"]},
    {"name": "Aster Hospitals", "domain": "asterhospitals.in", "category": "hospital", "tokens": ["asterhospital", "asterdm"]},
    {"name": "Kokilaben Hospital", "domain": "kokilabenhospital.com", "category": "hospital", "tokens": ["kokilaben"]},
    {"name": "Lilavati Hospital", "domain": "lilavatihospital.com", "category": "hospital", "tokens": ["lilavati"]},
    {"name": "Sankara Nethralaya", "domain": "sankaranethralaya.org", "category": "hospital", "tokens": ["sankaranethralaya"]},
    {"name": "Rainbow Hospitals", "domain": "rainbowhospitals.in", "category": "hospital", "tokens": ["rainbowhospital"]},
    {"name": "Wockhardt Hospitals", "domain": "wockhardthospitals.com", "category": "hospital", "tokens": ["wockhardt"]},
    {"name": "Tata Memorial Centre", "domain": "tmc.gov.in", "category": "hospital", "tokens": ["tatamemorial"]},
    {"name": "NIMHANS", "domain": "nimhans.ac.in", "category": "hospital", "tokens": ["nimhans"]},
    {"name": "Cloudnine Hospitals", "domain": "cloudninecare.com", "category": "hospital", "tokens": ["cloudnine"]},
    # ---- Pharmacy / e-pharmacy ----
    {"name": "Apollo Pharmacy", "domain": "apollopharmacy.in", "category": "pharmacy", "tokens": ["apollopharmacy"]},
    {"name": "Tata 1mg", "domain": "1mg.com", "category": "pharmacy", "tokens": ["1mg"]},
    {"name": "PharmEasy", "domain": "pharmeasy.in", "category": "pharmacy", "tokens": ["pharmeasy"]},
    {"name": "Netmeds", "domain": "netmeds.com", "category": "pharmacy", "tokens": ["netmeds"]},
    {"name": "MedPlus", "domain": "medplusmart.com", "category": "pharmacy", "tokens": ["medplus"]},
    {"name": "Truemeds", "domain": "truemeds.in", "category": "pharmacy", "tokens": ["truemeds"]},
    # ---- Diagnostics ----
    {"name": "Dr Lal PathLabs", "domain": "lalpathlabs.com", "category": "diagnostics", "tokens": ["lalpath"]},
    {"name": "Thyrocare", "domain": "thyrocare.com", "category": "diagnostics", "tokens": ["thyrocare"]},
    {"name": "Metropolis Healthcare", "domain": "metropolisindia.com", "category": "diagnostics", "tokens": ["metropolis"]},
    {"name": "SRL Diagnostics", "domain": "srldiagnostics.com", "category": "diagnostics", "tokens": ["srldiagnostics"]},
    {"name": "Redcliffe Labs", "domain": "redcliffelabs.com", "category": "diagnostics", "tokens": ["redcliffe"]},
    # ---- Insurance ----
    {"name": "Star Health Insurance", "domain": "starhealth.in", "category": "insurance", "tokens": ["starhealth"]},
    {"name": "HDFC ERGO", "domain": "hdfcergo.com", "category": "insurance", "tokens": ["hdfcergo"]},
    {"name": "Niva Bupa", "domain": "nivabupa.com", "category": "insurance", "tokens": ["nivabupa"]},
    {"name": "Care Health Insurance", "domain": "careinsurance.com", "category": "insurance", "tokens": ["careinsurance", "carehealth"]},
    {"name": "ICICI Lombard", "domain": "icicilombard.com", "category": "insurance", "tokens": ["icicilombard"]},
    # ---- Telemedicine / health platforms ----
    {"name": "Practo", "domain": "practo.com", "category": "telemedicine", "tokens": ["practo"]},
    {"name": "MediBuddy", "domain": "medibuddy.com", "category": "telemedicine", "tokens": ["medibuddy"]},
    {"name": "Lybrate", "domain": "lybrate.com", "category": "telemedicine", "tokens": ["lybrate"]},
    # ---- Government health portals ----
    {"name": "Ministry of Health (MoHFW)", "domain": "mohfw.gov.in", "category": "government", "tokens": ["mohfw"]},
    {"name": "Ayushman Bharat PM-JAY", "domain": "pmjay.gov.in", "category": "government", "tokens": ["pmjay", "ayushmanbharat"]},
    {"name": "Ayushman Bharat Digital Mission", "domain": "abdm.gov.in", "category": "government", "tokens": ["abdm"]},
    {"name": "CoWIN", "domain": "cowin.gov.in", "category": "government", "tokens": ["cowin"]},
]

OFFICIAL_DOMAINS = {b["domain"] for b in BRANDS}


def _label(domain: str) -> str:
    """First label of the registered domain, e.g. 'apollohospitals.com' -> 'apollohospitals'."""
    return domain.split(".")[0]


BRAND_LABELS = sorted({_label(b["domain"]) for b in BRANDS})
BRAND_TOKENS = sorted({t for b in BRANDS for t in b["tokens"]} | set(BRAND_LABELS))
BRAND_BY_DOMAIN = {b["domain"]: b for b in BRANDS}
