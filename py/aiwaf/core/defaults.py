"""
Shared defaults for AIWAF.
"""

# Login and admin pages get every check: exempting them by default left login forms with no
# brute-force limit. A site that wants them exempt lists them in AIWAF_EXEMPT_PATHS.
DEFAULT_EXEMPT_PATHS_DJANGO: list = []

# No extension patterns such as *.js: they matched any path ending that way, and front controllers
# and routes ending in a parameter run the app for those, so every check was skipped.
DEFAULT_EXEMPT_PATHS_FLASK = {
    "/favicon.ico",
    "/robots.txt",
    "/sitemap.xml",
    "/sitemap.txt",
    "/ads.txt",
    "/security.txt",
    "/.well-known/",
    "/apple-touch-icon.png",
    "/apple-touch-icon-precomposed.png",
    "/manifest.json",
    "/browserconfig.xml",
    "/health",
    "/healthcheck",
    "/ping",
    "/status",
    # No folder names such as /static/ or /images/: matched in any case whatever the app routes
    # there, they skipped every check for its own routes. The app's static folders are found.
}
