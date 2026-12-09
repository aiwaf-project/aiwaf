from django.db import models

class FeatureSample(models.Model):
    ip          = models.GenericIPAddressField(db_index=True)
    path_len    = models.IntegerField()
    kw_hits     = models.IntegerField()
    resp_time   = models.FloatField()
    status_idx  = models.IntegerField()
    burst_count = models.IntegerField()
    total_404   = models.IntegerField()
    label       = models.CharField(max_length=20, default="unlabeled")
    created_at  = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "WAF Feature Sample"
        verbose_name_plural = "WAF Feature Samples"
        indexes = [
            models.Index(fields=["ip"]),
            models.Index(fields=["created_at"]),
        ]

# Django names a model's table, permissions and migration state after its class, so renaming
# this class would make `makemigrations --noinput` delete the model and create a new one, and
# applying that would drop existing blocks. Code uses BlocklistEntry, defined below.
class BlacklistEntry(models.Model):
    class Meta:
        verbose_name = "Blocklist entry"
        verbose_name_plural = "Blocklist entries"

    ip_address = models.GenericIPAddressField(unique=True, db_index=True)
    reason     = models.CharField(max_length=100)
    extended_request_info = models.JSONField(blank=True, default=dict)
    reputation_reason = models.CharField(max_length=500, blank=True, default="")
    reasons = models.JSONField(blank=True, default=list)
    score = models.IntegerField(default=0)
    offenses = models.IntegerField(default=0)
    blocked_at = models.FloatField(null=True, blank=True)
    expires_at = models.FloatField(null=True, blank=True)
    duration = models.IntegerField(null=True, blank=True)
    permanent = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.ip_address} ({self.reason})"

class DynamicKeyword(models.Model):
    keyword      = models.CharField(max_length=100, unique=True)
    count        = models.PositiveIntegerField(default=0)
    last_updated = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-count']


# Model to store IP addresses that are exempt from blocklisting
class IPExemption(models.Model):
    ip_address = models.GenericIPAddressField(unique=True, db_index=True)
    reason     = models.CharField(max_length=100, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.ip_address} (Exempted: {self.reason})"


# MySQL may refuse unique CharFields longer than 255 characters (Django check mysql.W003).
EXEMPT_PATH_MAX_LENGTH = 255


class ExemptPath(models.Model):
    path = models.CharField(max_length=EXEMPT_PATH_MAX_LENGTH, unique=True, db_index=True)
    reason = models.CharField(max_length=200, blank=True, default="")
    enabled = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "Exempt Path"
        verbose_name_plural = "Exempt Paths"

    def __str__(self):
        return f"{self.path} ({'enabled' if self.enabled else 'disabled'})"


# Model to store request logs for AI-WAF training
class RequestLog(models.Model):
    ip_address = models.GenericIPAddressField(db_index=True)
    method = models.CharField(max_length=10)
    path = models.CharField(max_length=500)
    status_code = models.IntegerField()
    response_time = models.FloatField()
    user_agent = models.TextField(blank=True, default="")
    referer = models.CharField(max_length=500, blank=True, default="")
    content_length = models.CharField(max_length=20, blank=True, default="-")
    timestamp = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        verbose_name = "Request Log"
        verbose_name_plural = "Request Logs"
        indexes = [
            models.Index(fields=["ip_address"]),
            models.Index(fields=["timestamp"]),
            models.Index(fields=["status_code"]),
            models.Index(fields=["method"]),
        ]
        ordering = ['-timestamp']
    
    def __str__(self):
        return f"{self.ip_address} {self.method} {self.path} - {self.status_code}"


class AIModelArtifact(models.Model):
    name = models.CharField(max_length=100, unique=True, default="default")
    data = models.BinaryField()
    metadata = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "AI Model Artifact"
        verbose_name_plural = "AI Model Artifacts"

    def __str__(self):
        return f"{self.name} ({self.updated_at:%Y-%m-%d %H:%M:%S})"


class GeoBlockedCountry(models.Model):
    country_code = models.CharField(max_length=2, unique=True, db_index=True)
    reason = models.CharField(max_length=200, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "Geo Blocked Country"
        verbose_name_plural = "Geo Blocked Countries"

    def __str__(self):
        return self.country_code


# The name to use in code; the class keeps its registered name, as explained above.
BlocklistEntry = BlacklistEntry
