"""Django settings. Every deployment-specific value comes from the environment (see .env.example)."""

import os
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
VAR_DIR = BASE_DIR / "var"
VAR_DIR.mkdir(exist_ok=True)

load_dotenv(BASE_DIR / ".env")


def env_list(name: str, default: str = "") -> list[str]:
    return [item.strip() for item in os.environ.get(name, default).split(",") if item.strip()]


# --- Core ---------------------------------------------------------------------

DEBUG = os.environ.get("DJANGO_DEBUG", "true").lower() in {"1", "true", "yes"}

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "")
if not SECRET_KEY:
    if not DEBUG:
        raise ImproperlyConfigured("Set DJANGO_SECRET_KEY when DJANGO_DEBUG is false.")
    SECRET_KEY = "insecure-development-key-do-not-use-in-production"  # noqa: S105

ALLOWED_HOSTS = env_list("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1")

# In production, signing in to the admin requires HTTPS.
SESSION_COOKIE_SECURE = CSRF_COOKIE_SECURE = not DEBUG

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "django_bolt",
    "apps.core",
    "apps.knowledge",
    "apps.analytics",
    "apps.rag",
    "apps.evaluation",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

# --- Databases ----------------------------------------------------------------
# "default" holds the knowledge base. "analytics" is a separate business database that the
# SQL retriever may read. Keeping them apart means generated SQL can never reach user accounts.

_SQLITE_OPTIONS = {
    "timeout": 20,
    "transaction_mode": "IMMEDIATE",
    "init_command": "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;",
}

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": VAR_DIR / "knowledge.sqlite3",
        "OPTIONS": _SQLITE_OPTIONS,
    },
    "analytics": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": VAR_DIR / "analytics.sqlite3",
        "OPTIONS": _SQLITE_OPTIONS,
    },
}
DATABASE_ROUTERS = ["apps.analytics.router.AnalyticsRouter"]
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

# --- Internationalisation, static and media files -------------------------------

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"  # filled by collectstatic, which only production needs
if DEBUG:
    STATIC_ROOT.mkdir(exist_ok=True)  # otherwise django-bolt warns about it on every start

# Uploaded originals are read by the application only. There is no MEDIA_URL on purpose:
# documents in a knowledge base should not be downloadable by guessing a path.
MEDIA_ROOT = VAR_DIR / "media"

# --- API ------------------------------------------------------------------------

BOLT_API = ["config.api:api"]
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
BOLT_MAX_UPLOAD_SIZE = MAX_UPLOAD_BYTES + 64 * 1024  # room for the multipart envelope

# --- RAG ------------------------------------------------------------------------

RAG = {
    # "local", or any LangChain "provider:model" string such as "anthropic:claude-opus-5-6".
    "LLM": os.environ.get("RAG_LLM", "local"),
    "API_KEYS": env_list("RAG_API_KEYS"),
    "CHROMA_URL": os.environ.get("CHROMA_URL", ""),
    "CHROMA_PATH": VAR_DIR / "chroma",
    "TAVILY_API_KEY": os.environ.get("TAVILY_API_KEY", ""),
    # Local ONNX models, downloaded once into MODEL_CACHE.
    "MODEL_CACHE": VAR_DIR / "models",
    "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
    "RERANKER_MODEL": "Xenova/ms-marco-MiniLM-L-6-v2",
    "WHISPER_MODEL": "base.en",
    # Chunking, in characters.
    "CHUNK_SIZE": 700,
    "CHUNK_OVERLAP": 100,
}

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "{levelname} {asctime} {name} {message}", "style": "{"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
    "root": {"handlers": ["console"], "level": "WARNING"},
    "loggers": {
        "apps": {"level": "INFO"},
        "django.server": {"handlers": ["console"], "level": "INFO", "propagate": False},
    },
}
