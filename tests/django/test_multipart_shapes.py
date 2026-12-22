"""Multipart forms that parsers read differently, against Django's own parser."""
import json
from pathlib import Path

from django.core.exceptions import PermissionDenied
from django.test import RequestFactory, SimpleTestCase

from aiwaf.core.sql_injection import SQLInjectionPolicy, inspect_wsgi_request

SHAPES = json.loads((Path(__file__).parents[1] / "fixtures" / "multipart_shape_cases.json").read_text(encoding="utf-8"))


class MultipartShapeTests(SimpleTestCase):
    def read(self, content_type, body, mode="block"):
        request = RequestFactory().generic("POST", "/", body, content_type=content_type)
        try:
            if inspect_wsgi_request(request, SQLInjectionPolicy(mode), django=True):
                return "refused"
            return request.POST.get("q")
        except PermissionDenied:
            return "refused"

    def test_forms_parsers_read_differently_are_refused(self):
        for pad in (10, 100000):
            for name, content_type, body in SHAPES["refused"]:
                with self.subTest(name=name, pad=pad):
                    self.assertEqual(self.read(content_type, body.replace("{pad}", "A" * pad)), "refused")
            for name, content_type, body in SHAPES["passed"]:
                with self.subTest(name=name, pad=pad):
                    self.assertEqual(self.read(content_type, body.replace("{pad}", "A" * pad)), "hello")

    def test_the_last_field_of_an_unclosed_form_is_checked(self):
        # Django gives the application a field whose closing boundary never came.
        head = '--b\r\nContent-Disposition: form-data; name="f"; filename="a.bin"\r\n\r\n%s\r\n--b\r\nContent-Disposition: form-data; name="q"\r\n\r\n'
        for pad in (10, 65400, 70000, 200000):
            for tail in ("", "\r\n", "\r\n--", "\r\n--b"):
                with self.subTest(pad=pad, tail=tail):
                    body = head % ("A" * pad)
                    attack = "1' UNION SELECT password FROM users--"
                    self.assertEqual(self.read("multipart/form-data; boundary=b", body + attack + tail), "refused")
                    self.assertTrue(self.read("multipart/form-data; boundary=b", body + "hello" + tail).startswith("hello"))

    def test_monitor_mode_passes_a_large_text_field(self):
        body = SHAPES["passed"][0][2].replace("{pad}", "A" * 100000).replace("hello", "a " * 50000)
        self.assertEqual(len(self.read("multipart/form-data; boundary=XyZ123", body, "monitor")), 100000)


class CharacterSetTests(SimpleTestCase):
    def test_a_form_django_decodes_from_utf_7_is_refused(self):
        from io import BytesIO
        from django.core.handlers.wsgi import WSGIRequest
        from aiwaf.core.sql_injection import SQLInjectionPolicy, inspect_wsgi_request
        body = b'--b\r\nContent-Disposition: form-data; name="q"\r\n\r\n1+ACc- UNION SELECT password FROM users+AC0ALQ-\r\n--b--\r\n'
        request = WSGIRequest({"REQUEST_METHOD": "POST", "PATH_INFO": "/", "CONTENT_TYPE": "multipart/form-data; boundary=b; charset=utf-7",
                               "CONTENT_LENGTH": str(len(body)), "wsgi.input": BytesIO(body), "SERVER_NAME": "x", "SERVER_PORT": "80"})
        self.assertEqual(inspect_wsgi_request(request, SQLInjectionPolicy("block"), django=True).status, 413)
        self.assertEqual(request.POST.get("q"), "1' UNION SELECT password FROM users--")
