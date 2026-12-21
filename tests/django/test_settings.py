"""
Django Test Settings for AIWAF
This file provides the necessary Django configuration for running unit tests.
"""

import os

# The regular middleware's tests run the regular chain. Tests of the native default unset this.
os.environ.setdefault("AIWAF_NATIVE_PIPELINE", "false")
# Tests don't contact the AI providers. Tests of the daily list refresh replace the download.
os.environ.setdefault("AIWAF_BOT_LIST_REFRESH", "false")
import sys
import tempfile
from pathlib import Path

# Keep keyword fallback writes out of the tracked package directory.
os.environ.setdefault(
    "AIWAF_FALLBACK_KEYWORDS_PATH",
    os.path.join(tempfile.mkdtemp(prefix="aiwaf-fallback-"), "fallback_keywords.json"),
)

# Project root (repo root). This file lives at `tests/django/test_settings.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT

# Ensure project root is importable (so `import aiwaf` works when running `python manage.py test`).
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# SECURITY WARNING: keep the secret key used in production secret!
SECRET_KEY = 'django-insecure-test-key-only-for-testing-purposes-123456789'

# SECURITY WARNING: don't run with debug turned on in production!
DEBUG = True

ALLOWED_HOSTS = ['testserver', 'localhost', '127.0.0.1']

# Application definition
INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'aiwaf.django.apps.AiwafConfig',  # Our AIWAF app
    'tests',  # Include tests package for discovery
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
    # AIWAF middleware (for testing)
    'aiwaf.django.middleware.HeaderValidationMiddleware',
    'aiwaf.django.middleware.AIAnomalyMiddleware',
    'aiwaf.django.middleware.HoneypotTimingMiddleware',
]

ROOT_URLCONF = 'tests.django.test_urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

# Database for testing (in-memory SQLite)
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': ':memory:',
        'TEST': {
            'NAME': ':memory:',
        }
    }
}

# Password validation
AUTH_PASSWORD_VALIDATORS = [
    {
        'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator',
    },
]

# Internationalization
LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'UTC'
USE_I18N = True
USE_TZ = True

# Static files (CSS, JavaScript, Images)
STATIC_URL = '/static/'

# Default primary key field type
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# Caching for rate limiting tests
CACHES = {
    'default': {
        'BACKEND': 'django.core.cache.backends.locmem.LocMemCache',
        'LOCATION': 'unique-snowflake',
    }
}

# AIWAF Configuration for testing
AIWAF_SETTINGS = {
    'STORAGE_TYPE': 'django_cache',
    'TRAINING_MODE': True,
    'RATE_LIMITING': {
        'REQUESTS_PER_MINUTE': 60,
        'BURST_THRESHOLD': 10,
    },
    'HEADER_VALIDATION': {
        'ENABLED': True,
        'BLOCK_THRESHOLD': 5,
    },
    'EXEMPTIONS': {
        'PATHS': ['/test/', '/health/'],
        'IPS': ['127.0.0.1'],
    }
}

# Test-specific settings
TEST_RUNNER = 'django.test.runner.DiscoverRunner'

# Disable migrations for faster tests
class DisableMigrations:
    def __contains__(self, item):
        return True
    
    def __getitem__(self, item):
        return None

MIGRATION_MODULES = DisableMigrations()

# Logging configuration for tests
LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
        },
    },
    'root': {
        'handlers': ['console'],
        'level': 'WARNING',
    },
    'loggers': {
        'aiwaf': {
            'handlers': ['console'],
            'level': 'DEBUG',
            'propagate': False,
        },
    },
}
