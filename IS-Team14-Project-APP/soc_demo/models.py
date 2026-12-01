import uuid
from datetime import timedelta

from django.conf import settings
from django.db import models, transaction
from django.utils import timezone


class GatewayMode(models.TextChoices):
    OBSERVE = "observe", "Observe"
    ENFORCE = "enforce", "Enforce"


class Event(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    received_at = models.DateTimeField(default=timezone.now, db_index=True)
    source_ip = models.GenericIPAddressField(null=True, db_index=True)
    method = models.CharField(max_length=64)
    path = models.CharField(max_length=320)
    body_bytes = models.PositiveIntegerField(default=0)
    action = models.CharField(max_length=16, default="processing", db_index=True)
    reason = models.CharField(max_length=48, blank=True)
    http_status = models.PositiveSmallIntegerField(null=True)
    duration_ms = models.PositiveIntegerField(null=True)
    detector = models.CharField(max_length=12)
    gateway_mode = models.CharField(max_length=8, choices=GatewayMode.choices, default=GatewayMode.OBSERVE)
    detection_status = models.CharField(max_length=16, default="pending", db_index=True)
    flagged = models.BooleanField(null=True, db_index=True)
    evidence = models.JSONField(default=dict)


class DetectionLabel(models.Model):
    event = models.ForeignKey(Event, on_delete=models.CASCADE, related_name="labels")
    label = models.CharField(max_length=128, db_index=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=("event", "label"), name="soc_unique_event_label")
        ]


class Review(models.Model):
    class Verdict(models.TextChoices):
        BENIGN = "benign", "Benign"
        ATTACK = "confirmed_attack", "Confirmed attack"
        FALSE_POSITIVE = "false_positive", "False positive"

    event = models.ForeignKey(Event, on_delete=models.CASCADE, related_name="reviews")
    analyst = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT)
    verdict = models.CharField(max_length=20, choices=Verdict.choices)
    notes = models.CharField(max_length=1000, blank=True)
    created_at = models.DateTimeField(default=timezone.now)


class Block(models.Model):
    source_ip = models.GenericIPAddressField(db_index=True)
    reason = models.CharField(max_length=240)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, on_delete=models.PROTECT)
    created_at = models.DateTimeField(default=timezone.now)
    expires_at = models.DateTimeField(db_index=True)
    revoked_at = models.DateTimeField(null=True)
    superseded = models.BooleanField(default=False)
    related_event = models.ForeignKey(Event, null=True, on_delete=models.SET_NULL)

    @classmethod
    def active(cls, now=None):
        return cls.objects.filter(
            expires_at__gt=now or timezone.now(), revoked_at__isnull=True, superseded=False,
        )

    @classmethod
    @transaction.atomic
    def block_model_attack(cls, event, model):
        now = timezone.now()
        if cls.active(now).filter(source_ip=event.source_ip).exists():
            return
        cls.objects.filter(source_ip=event.source_ip, revoked_at__isnull=True,
                           superseded=False, expires_at__lte=now).update(superseded=True)
        labels = [item["label"] for item in model["scores"] if item["active"]]
        block = cls.objects.create(source_ip=event.source_ip, related_event=event,
                                   reason=("SecBERT: " + ", ".join(labels))[:240],
                                   expires_at=now + timedelta(minutes=10))
        AuditEntry.objects.create(action="auto_block", target=str(block.pk))

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=("source_ip",), condition=models.Q(revoked_at__isnull=True, superseded=False),
                name="soc_one_open_block_per_ip",
            ),
        ]


class AuditEntry(models.Model):
    GATEWAY_MODE_CHANGE = "set_gateway_mode"

    actor = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, on_delete=models.PROTECT)
    action = models.CharField(max_length=20)
    target = models.CharField(max_length=64)
    created_at = models.DateTimeField(default=timezone.now)

    @classmethod
    def gateway_mode(cls):
        return (
            cls.objects.filter(action=cls.GATEWAY_MODE_CHANGE)
            .order_by("-pk")
            .values_list("target", flat=True)
            .first()
            or GatewayMode.OBSERVE
        )

class RequestSnapshot(models.Model):
    event = models.OneToOneField(Event, primary_key=True, on_delete=models.CASCADE)
    expires_at = models.DateTimeField(db_index=True)
    content = models.JSONField()
