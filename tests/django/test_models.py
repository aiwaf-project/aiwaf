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
