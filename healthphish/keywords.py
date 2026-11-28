"""Keyword resources for healthcare-specific and generic phishing cues.

India-specific lure vocabulary is grounded in CERT-In advisories, common UPI/Aadhaar
social-engineering patterns, and ABHA/PM-JAY scheme impersonation reports.
"""

HEALTH_KEYWORDS = [
    # Core medical terms
    "hospital", "clinic", "doctor", "appointment", "pharmacy", "pharma", "medic", "health",
    "diagnostic", "pathlab", "patient", "prescription", "insurance", "mediclaim", "cashless",
    "telemedicine", "teleconsult", "ayushman", "abha", "vaccine", "covid", "cowin", "ambulance",
    "surgery", "cardio", "dental", "ortho", "wellness", "nursing", "labtest", "labreport",
    "blood", "lab", "labs", "report", "opd", "tpa",
    # India-specific government health scheme terms (ABHA / ABDM / NHA)
    "healthid", "abdm", "pmjay", "esanjeevani", "nhm", "mohfw", "cghs", "esis", "echs",
    # Additional clinical terms commonly used in phishing lures
    "consult", "specialist", "radiology", "pathology", "physiotherapy", "rehabilitation",
    "oncology", "gynaecology", "pediatric", "paediatric", "neurology", "dermatology",
    "ophthalmology", "urology", "nephrology", "gastro", "icu", "emergency",
]

CATEGORY_KEYWORDS = {
    "hospital": [
        "hospital", "clinic", "doctor", "opd", "surgery", "cardio", "dental", "ortho",
        "nursing", "ambulance", "appointment", "emergency", "icu", "specialist",
        "pediatric", "paediatric", "oncology", "neurology", "radiology",
    ],
    "pharmacy": [
        "pharmacy", "pharma", "medicine", "medic", "chemist", "drug", "prescription",
        "generic", "otc", "dispensary", "drugstore",
    ],
    "diagnostics": [
        "diagnostic", "pathlab", "lab", "labs", "labtest", "labreport", "blood",
        "scan", "report", "pathology", "radiology", "xray", "mri", "ct-scan",
        "ultrasound", "biopsy", "hemogram", "thyroid", "ecg", "echo",
    ],
    "insurance": [
        "insurance", "mediclaim", "cashless", "claim", "policy", "tpa", "premium",
        "floater", "copay", "deductible", "portability", "renewal", "reimbursement",
        "nhps", "cghs", "esis", "echs",
    ],
    "telemedicine": [
        "telemedicine", "teleconsult", "telehealth", "ehealth", "consult",
        "esanjeevani", "videoconsult", "onlinedoctor", "virtualclinic",
    ],
    "government": [
        "ayushman", "abha", "pmjay", "cowin", "abdm", "mohfw", "vaccine", "covid",
        "esanjeevani", "nhm", "healthid", "cghs", "esis", "echs", "nikshay",
        "janaushadhi", "pradhanmantri",
    ],
}

URGENCY_KEYWORDS = [
    # Generic urgency / social-engineering lures
    "urgent", "immediate", "verify", "update", "suspend", "blocked", "expire", "confirm",
    "secure", "alert", "warning", "limited", "free", "reward", "gift", "bonus", "refund",
    "cashback", "offer", "winner", "claim",
    # India-specific health-scheme lure words seen in CERT-In advisories
    "activate", "reactivate", "expired", "deadline", "missedcall", "missed-call",
    "lastchance", "last-chance", "helpline", "tollfree", "toll-free",
    "apply", "eligible", "eligibility", "enroll", "enrollment", "register",
    "download", "ecard", "e-card", "linkaadhaar", "link-aadhaar",
    "getcard", "getbenefits", "avail", "grab", "hurry",
    # Health-scheme impersonation action words
    "pmjayclaim", "ayushmanclaim", "abhaid", "healthcard", "healthcardapply",
    "cowinverify", "vaccinecertificate", "boosterdose",
]

SENSITIVE_KEYWORDS = [
    # Standard credential / PII keywords
    "login", "signin", "otp", "password", "passwd", "aadhaar", "aadhar", "pan", "kyc", "upi",
    "bank", "card", "cvv", "pin", "account", "credential", "payment", "pay",
    # India-specific sensitive identifiers
    "abhanumber", "abha-number", "healthid", "health-id",
    "pancard", "pan-card", "aadhaarcard", "aadhaar-card",
    "voterid", "voter-id", "drivinglicence", "driving-licence",
    "bankaccount", "bank-account", "ifsc", "micr",
    "upiid", "upi-id", "gpay", "phonepe", "paytm",
    "netbanking", "net-banking", "mpin", "atm",
    # Authentication / session words used in phishing URLs
    "authenticate", "2fa", "totp", "session", "token", "reset", "change-password",
    "forgot", "recover", "verification", "validate",
]

SUSPICIOUS_TLDS = {
    # High-abuse free / cheap TLDs
    "xyz", "top", "click", "online", "site", "icu", "club", "live", "buzz", "shop", "work",
    "tk", "ml", "ga", "cf", "gq", "cyou", "rest", "fit", "link", "support", "vip", "cfd",
    "sbs", "monster", "lol", "loan",
    # Additional TLDs commonly seen in Indian healthcare phishing
    "pw", "cc", "ws", "biz", "info", "mobi", "name",
    "digital", "tech", "store", "app", "dev", "page",
    "uno", "bond", "hair", "beauty", "skin",
}

TRUSTED_SUFFIXES = {
    "gov.in", "nic.in", "ac.in", "edu.in", "edu", "gov",
    # Additional trusted Indian government / institutional suffixes
    "res.in", "mil.in",
}

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "cutt.ly", "rb.gy",
    "shorturl.at", "tiny.cc", "rebrand.ly", "lnkd.in",
    # Additional shorteners used in Indian phishing SMS / WhatsApp campaigns
    "wa.me", "m.me", "tiny.one", "qr.ae", "clck.ru",
}

# Two-label public suffixes that matter for Indian and common domains (offline, no PSL download).
SECOND_LEVEL_SUFFIXES = {
    "co.in", "org.in", "net.in", "gov.in", "nic.in", "ac.in", "res.in", "edu.in", "firm.in",
    "gen.in", "ind.in", "co.uk", "org.uk", "ac.uk", "com.au", "co.za", "com.br", "co.nz",
}


def kw_present(text: str, kw: str, tokens: set[str]) -> bool:
    """Substring match for long keywords, whole-token match for short ones (avoids 'pan' in 'company')."""
    return (kw in text) if len(kw) >= 5 else (kw in tokens)
