"""Django header validation: search crawlers confirmed by DNS; a User-Agent alone never blocklists."""

import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'tests.test_settings')

import django
django.setup()

from django.core.exceptions import PermissionDenied
from django.test import override_settings

from aiwaf.core import crawler_verification as cv
from aiwaf.django.middleware import HeaderValidationMiddleware
from tests.django.base_test import AIWAFMiddlewareTestCase

GOOGLEBOT = "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)"


class CrawlerVerificationTestCase(AIWAFMiddlewareTestCase):
    def setUp(self):
        super().setUp()
        cv.clear_cache()

    def tearDown(self):
        cv.clear_cache()
        super().tearDown()

    def _run(self, ip, user_agent, **headers):
        request = self.factory.get("/page/", HTTP_USER_AGENT=user_agent, REMOTE_ADDR=ip, **headers)
        with patch("aiwaf.django.middleware.get_ip", return_value=ip):
            return HeaderValidationMiddleware(self.mock_get_response).process_request(request)

    @override_settings(AIWAF_USE_RUST=False)
    def test_a_confirmed_crawler_passes_and_a_fake_one_is_refused_not_blocklisted(self):
        with patch.object(cv, "_confirm_by_dns", lambda ip, domains: ip == "66.249.66.1"), \
                patch("aiwaf.django.middleware.BlocklistManager.block") as block:
            # A real crawler sends few headers; once confirmed it skips the header checks.
            self.assertIsNone(self._run("66.249.66.1", GOOGLEBOT))
            with self.assertRaises(PermissionDenied):
                self._run("203.0.113.9", GOOGLEBOT, HTTP_ACCEPT="text/html")
            with self.assertRaises(PermissionDenied):
                self._run("203.0.113.10", "curl/8.4.0", HTTP_ACCEPT="*/*")
            block.assert_not_called()

    @override_settings(AIWAF_USE_RUST=False, AIWAF_VERIFY_CRAWLERS=False)
    def test_verification_can_be_turned_off(self):
        with patch.object(cv, "_confirm_by_dns", lambda ip, domains: False):
            self.assertIsNone(self._run("203.0.113.9", GOOGLEBOT, HTTP_ACCEPT="text/html",
                                        HTTP_ACCEPT_LANGUAGE="en", HTTP_ACCEPT_ENCODING="gzip"))

    @override_settings(AIWAF_USE_RUST=False)
    def test_a_listed_ai_bot_passes_when_allowed(self):
        def listed(bot):
            return next(b for b in cv._registry()["bots"] if b["id"] == bot)["ranges"][0].split("/")[0]

        gptbot = "Mozilla/5.0 (compatible; GPTBot/1.2)"
        self.assertIsNone(self._run(listed("oai-searchbot"), "Mozilla/5.0 (compatible; OAI-SearchBot/1.0)"))
        with self.assertRaises(PermissionDenied):
            self._run(listed("gptbot"), gptbot)
        with override_settings(AIWAF_ALLOWED_BOTS=["gptbot"]):
            self.assertIsNone(self._run(listed("gptbot"), gptbot))

    @override_settings(AIWAF_USE_RUST=False, AIWAF_DATA_DIR="/data")
    def test_the_lists_are_refreshed_only_when_turned_on(self):
        with patch.object(cv, "_check_lists") as check:
            for _ in range(2):
                with self.assertRaises(PermissionDenied):
                    self._run("203.0.113.9", "Mozilla/5.0 (compatible; OAI-SearchBot/1.0)")
            check.assert_not_called()
            with override_settings(AIWAF_BOT_LIST_REFRESH=True), self.assertRaises(PermissionDenied):
                self._run("203.0.113.9", "Mozilla/5.0 (compatible; OAI-SearchBot/1.0)")
            self.assertEqual(check.call_args.args[0], os.path.join("/data", "bot_lists.json"))
