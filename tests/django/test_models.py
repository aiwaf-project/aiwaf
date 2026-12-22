from django.test import TestCase

from aiwaf.django.models import (
    AIModelArtifact,
    BlocklistEntry,
    ExemptPath,
    GeoBlockedCountry,
    IPExemption,
    RequestLog,
)


class TestModelStrings(TestCase):
    def test_all_model_string_representations(self):
        blocked = BlocklistEntry.objects.create(ip_address="203.0.113.1", reason="test")
        exempt = IPExemption.objects.create(ip_address="203.0.113.2", reason="test")
        path = ExemptPath.objects.create(path="/health")
        request = RequestLog.objects.create(
            ip_address="203.0.113.3",
            method="GET",
            path="/",
            status_code=200,
            response_time=0.1,
        )
        artifact = AIModelArtifact.objects.create(name="test", data=b"{}")
        country = GeoBlockedCountry.objects.create(country_code="US")
        self.assertIn("203.0.113.1", str(blocked))
        self.assertIn("Exempted", str(exempt))
        self.assertIn("enabled", str(path))
        self.assertIn("GET", str(request))
        self.assertIn("test", str(artifact))
        self.assertEqual(str(country), "US")


class TestExemptPathLength(TestCase):
    def test_unique_path_fits_mysql_limit(self):
        # mysql.W003: MySQL may not allow unique CharFields longer than 255.
        field = ExemptPath._meta.get_field("path")
        self.assertTrue(field.unique)
        self.assertLessEqual(field.max_length, 255)

    def test_store_refuses_paths_over_the_limit(self):
        from aiwaf.django.storage import ModelPathExemptionStore

        with self.assertLogs("aiwaf", level="WARNING"):
            ModelPathExemptionStore.add_exemption("/" + "a" * 255)
        self.assertFalse(ExemptPath.objects.exists())
        ModelPathExemptionStore.add_exemption("/" + "a" * 254)
        self.assertTrue(ModelPathExemptionStore.is_exempted("/" + "a" * 254))


class TestPermanentBlockStaysPermanent(TestCase):
    def test_a_later_block_keeps_a_permanent_block_permanent(self):
        from aiwaf.django.models import BlocklistEntry
        from aiwaf.django.storage import ModelBlocklistStore

        BlocklistEntry.objects.create(ip_address="203.0.113.60", reason="admin: known attacker", permanent=True)
        ModelBlocklistStore.block_ip("203.0.113.60", "flood")
        entry = BlocklistEntry.objects.get(ip_address="203.0.113.60")
        self.assertTrue(entry.permanent)
        self.assertIsNone(entry.expires_at)
        self.assertEqual(entry.reason, "flood")


class TestNoDefaultLoginExemption(TestCase):
    def test_login_and_admin_pages_are_not_exempt_by_default(self):
        from django.test import override_settings
        from aiwaf.django.utils import is_exempt_path

        with override_settings(AIWAF_EXEMPT_PATHS=[]):
            for path in ("/admin/", "/admin/login/", "/login/", "/accounts/login/", "/auth/login/", "/signin/"):
                self.assertFalse(is_exempt_path(path), path)


class TestStaticFoldersExempt(TestCase):
    def test_static_and_media_folders_are_exempt_and_extensions_elsewhere_are_not(self):
        from django.test import override_settings
        from aiwaf.django.utils import is_exempt_path

        with override_settings(STATIC_URL="/static/", MEDIA_URL="/uploads/", AIWAF_EXEMPT_PATHS=[]):
            self.assertTrue(is_exempt_path("/static/app.js"))
            self.assertTrue(is_exempt_path("/uploads/a.png"))
            self.assertFalse(is_exempt_path("/users/a.js"))
        with override_settings(STATIC_URL="/static/", AIWAF_EXEMPT_STATIC=False, AIWAF_EXEMPT_PATHS=[]):
            self.assertFalse(is_exempt_path("/static/app.js"))

    def test_header_check_skips_the_static_folder_only(self):
        from django.http import HttpResponse
        from django.test import RequestFactory, override_settings
        from aiwaf.django.middleware import HeaderValidationMiddleware

        middleware = HeaderValidationMiddleware(lambda request: HttpResponse("APP"))
        factory = RequestFactory()
        with override_settings(STATIC_URL="/static/", AIWAF_EXEMPT_PATHS=[]):
            self.assertTrue(middleware._is_static_request(factory.get("/static/app.css")))
            # A file extension or another case may be any route of the app.
            self.assertFalse(middleware._is_static_request(factory.get("/items/app.js")))
            self.assertFalse(middleware._is_static_request(factory.get("/STATIC/app.css")))
            self.assertFalse(middleware._is_static_request(factory.get("/assets/app.css")))

    def test_folders_match_by_case_and_lose_the_exemption_where_views_are_routed(self):
        from django.http import HttpResponse
        from django.test import override_settings
        from django.urls import path, re_path
        from django.views.static import serve
        from aiwaf.django.utils import is_exempt_path

        view = lambda request, **kwargs: HttpResponse("APP")
        files_only = type("files_only", (), dict(urlpatterns=[re_path(r"^uploads/(?P<path>.*)$", serve), path("users/<name>", view)]))
        download = type("download", (), dict(urlpatterns=[path("uploads/<path:name>", view)]))
        deep = type("deep", (), dict(urlpatterns=[path("<slug:section>/<int:item>/edit", view)]))
        with override_settings(STATIC_URL="/static/", MEDIA_URL="/uploads/", AIWAF_EXEMPT_PATHS=[], ROOT_URLCONF=deep):
            self.assertFalse(is_exempt_path("/uploads/1/edit"))
        class Anything:
            regex = ".+"

            def to_python(self, value):
                return value

            def to_url(self, value):
                return value
        from django.urls import converters, register_converter
        register_converter(Anything, "aiwafanything")
        try:
            custom = type("custom", (), dict(urlpatterns=[path("<aiwafanything:page>", view)]))
            with override_settings(STATIC_URL="/static/", MEDIA_URL="/uploads/", AIWAF_EXEMPT_PATHS=[], ROOT_URLCONF=custom):
                self.assertFalse(is_exempt_path("/uploads/x"))
        finally:
            # Registered converters are global: other tests expect only Django's own.
            converters.REGISTERED_CONVERTERS.pop("aiwafanything", None)
            converters.get_converters.cache_clear()
        with override_settings(USE_I18N=True, STATIC_URL="/static/", MEDIA_URL="/uploads/", AIWAF_EXEMPT_PATHS=[]):
            from django.conf.urls.i18n import i18n_patterns
            localized = type("localized", (), dict(urlpatterns=i18n_patterns(
                path("<slug:s>/<int:item>/edit", view), prefix_default_language=False)))
            from django.utils import translation
            # Read while another language is active, as during a request for /fr/...
            with override_settings(ROOT_URLCONF=localized, LANGUAGES=[("en", "English"), ("fr", "French")]), \
                    translation.override("fr"):
                self.assertFalse(is_exempt_path("/uploads/5/edit"))
            with override_settings(ROOT_URLCONF=localized):
                self.assertFalse(is_exempt_path("/uploads/5/edit"))
        catch_all = type("catch_all", (), dict(urlpatterns=[path("<path:page>", view)]))
        with override_settings(STATIC_URL="/static/", MEDIA_URL="/uploads/", AIWAF_EXEMPT_PATHS=[], ROOT_URLCONF=files_only):
            self.assertTrue(is_exempt_path("/uploads/a.png"))
            self.assertTrue(is_exempt_path("/static/app.js"))
            # Django routes by exact case: /STATIC/x isn't the static folder.
            self.assertFalse(is_exempt_path("/STATIC/app.js"))
        with override_settings(STATIC_URL="/static/", MEDIA_URL="/uploads/", AIWAF_EXEMPT_PATHS=[], ROOT_URLCONF=download):
            self.assertFalse(is_exempt_path("/uploads/report.pdf"))
            self.assertTrue(is_exempt_path("/static/app.js"))
        with override_settings(STATIC_URL="/static/", MEDIA_URL="/uploads/", AIWAF_EXEMPT_PATHS=[], ROOT_URLCONF=catch_all):
            self.assertFalse(is_exempt_path("/uploads/report.pdf"))
            self.assertFalse(is_exempt_path("/static/app.js"))
        # A request routed with its own URLconf (host-routing middleware) is checked against it.
        with override_settings(STATIC_URL="/static/", MEDIA_URL="/uploads/", AIWAF_EXEMPT_PATHS=[], ROOT_URLCONF=files_only):
            self.assertFalse(is_exempt_path("/uploads/report.pdf", download))
            self.assertTrue(is_exempt_path("/uploads/report.pdf"))

    def test_folders_under_a_script_prefix_are_checked_against_the_urlconf(self):
        from django.http import HttpResponse
        from django.test import override_settings
        from django.urls import path, set_script_prefix, get_script_prefix
        from aiwaf.django.utils import is_exempt_path

        view = lambda request, **kwargs: HttpResponse("APP")
        download = type("download", (), dict(urlpatterns=[path("media/<path:name>", view)]))
        before = get_script_prefix()
        set_script_prefix("/app/")
        try:
            with override_settings(STATIC_URL="/app/static/", MEDIA_URL="/app/media/", AIWAF_EXEMPT_PATHS=[],
                                   ROOT_URLCONF=download):
                self.assertFalse(is_exempt_path("/app/media/r.pdf"))
                self.assertTrue(is_exempt_path("/app/static/app.js"))
        finally:
            set_script_prefix(before)
