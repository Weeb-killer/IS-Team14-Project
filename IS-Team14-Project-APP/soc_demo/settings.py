"""Local SOC demo settings shared by the gateway and dashboard."""
import os
from pathlib import Path

os.environ.setdefault("TRAINING_REPO", str(Path(__file__).resolve().parents[2]))

from secbert_app import settings as legacy

BASE_DIR = legacy.BASE_DIR
STATE_DIR = Path(os.environ.get("SOC_DEMO_STATE", BASE_DIR / "soc_demo" / ".local")).resolve()
RUN_MODE = "real"
SQL_INJECTION_THRESHOLD = legacy.positive("SOC_SQL_INJECTION_THRESHOLD", 0.95, float)
if not 0 < SQL_INJECTION_THRESHOLD <= 1:
    raise ValueError("SOC_SQL_INJECTION_THRESHOLD must be a probability in (0, 1].")
ENFORCE_TIMEOUT = legacy.positive("SOC_ENFORCE_TIMEOUT", 5.0, float)

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY") or legacy.SECRET_KEY
DEBUG = False
ALLOWED_HOSTS = ["localhost"]
ROOT_URLCONF = "soc_demo.urls"
INSTALLED_APPS = ["django.contrib.auth", "django.contrib.contenttypes", "django.contrib.sessions",
                  "soc_demo"]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
]
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": STATE_DIR / "soc.sqlite3",
        "OPTIONS": {
            "timeout": 3,
            "init_command": "PRAGMA journal_mode=WAL;",
            "transaction_mode": "IMMEDIATE",
        },
    },
}
USE_TZ = True
TIME_ZONE = legacy.TIME_ZONE
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
SESSION_COOKIE_NAME = "team14_soc_session"
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_AGE = 4 * 3600
CSRF_COOKIE_NAME = "team14_soc_csrf"
SECURE_REFERRER_POLICY = "no-referrer"
X_FRAME_OPTIONS = "DENY"

# Compatibility with the existing HTTP request, forwarding and detector adapters.
for name in (
    "GATEWAY_UPSTREAM", "GATEWAY_MAX_BODY", "GATEWAY_MAX_RESPONSE", "GATEWAY_UPSTREAM_TIMEOUT",
    "SECBERT_CHECKPOINT", "SECBERT_PROBE_BANK", "SECBERT_DEVICE", "OWASP_CRS", "CRS_PARANOIA",
    "MODEL_TIMEOUT", "MODEL_STARTUP_TIMEOUT", "CRS_TIMEOUT", "CRS_STARTUP_TIMEOUT",
):
    globals()[name] = getattr(legacy, name)

SECBERT_CHECKPOINT = legacy.SECBERT_CHECKPOINT or str(BASE_DIR / "artifacts" / "secbert-frozen")
