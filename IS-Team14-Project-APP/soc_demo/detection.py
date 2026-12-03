"""Run observation off the request path using a single bounded local worker."""
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

from django.conf import settings
from django.db import close_old_connections, transaction

from gateway.inspectors import get_inspectors, unknown
from gateway.request import Request
from .models import DetectionLabel, Event
from .thresholds import ThresholdConfigurationError, read_overrides

logger = logging.getLogger(__name__)
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="soc-detection")
capacity = threading.BoundedSemaphore(32)


def verify_model():
    """Load and warm the same model process used for subsequent requests."""
    inspector = get_inspectors().model
    if inspector is None:
        raise RuntimeError("SecBERT checkpoint is not configured.")
    request = Request(
        method=b"GET", target=b"/", version="HTTP/1.1",
        headers=((b"Host", b"localhost"),), body=b"",
        peer=("127.0.0.1", 0), local=("127.0.0.1", 18080),
    )
    # The first CPU inference also initializes kernels and needs a longer deadline.
    inference_timeout = inspector.timeout
    inspector.timeout = max(inference_timeout, 30)
    try:
        result = inspector.inspect(request)
    finally:
        inspector.timeout = inference_timeout
    if result.get("status") != "complete":
        inspector.close()
        raise RuntimeError(f"SecBERT startup failed: {result.get('error', 'unknown')}")


def active_threshold_overrides():
    try:
        return read_overrides()
    except ThresholdConfigurationError as exc:
        logger.warning("Using default SecBERT thresholds: %s", exc)
        return {}


def apply_demo_threshold(model, overrides=None):
    if model.get("status") != "complete":
        return model
    overrides = {} if overrides is None else overrides
    scores = []
    for item in model["scores"]:
        label = item["label"]
        if label in overrides or label == "sql_injection":
            threshold = overrides.get(label, settings.SQL_INJECTION_THRESHOLD)
            item = {**item, "checkpoint_threshold": item["threshold"], "threshold": threshold,
                    "active": item["probability"] >= threshold}
        scores.append(item)
    return {**model, "scores": scores, "would_block": any(item["active"] for item in scores)}


def detect(event_id, request, overrides=None):
    close_old_connections()
    try:
        if overrides is None:
            overrides = active_threshold_overrides()
        model, crs = get_inspectors().inspect(request)
        model = apply_demo_threshold(model, overrides)
        # Keep rule identifiers and field names without retaining matched request values.
        for hit in crs.get("hits", []):
            hit["field"] = (hit.get("field") or "").split(":", 1)[0]
        complete = model.get("status") == "complete"
        flagged = model.get("would_block") if complete else None
        if crs.get("status") == "complete" and crs.get("would_block") is True:
            flagged = True
        with transaction.atomic():
            Event.objects.filter(pk=event_id, detection_status="pending").update(
                detection_status="complete" if complete else "unknown",
                flagged=flagged, evidence={"model": model, "crs": crs},
            )
            DetectionLabel.objects.bulk_create([
                DetectionLabel(event_id=event_id, label=item["label"])
                for item in model.get("scores", []) if item.get("active")
            ])
        return model
    except Exception:
        logger.exception("Detection failed for event %s", event_id)
        model = unknown("inspection_failed")
        Event.objects.filter(pk=event_id, detection_status="pending").update(
            detection_status="unknown", evidence={"model": model}
        )
        return model
    finally:
        close_old_connections()
        capacity.release()


def submit(event_id, request):
    if not capacity.acquire(blocking=False):
        Event.objects.filter(pk=event_id).update(detection_status="skipped")
        return
    try:
        # Capture the settings before queueing so a save affects subsequent requests.
        return executor.submit(detect, event_id, request, active_threshold_overrides())
    except RuntimeError:
        capacity.release()
        Event.objects.filter(pk=event_id).update(detection_status="skipped")


def enforcement_model(future):
    if future is None:
        return unknown("queue_unavailable")
    try:
        return future.result(timeout=settings.ENFORCE_TIMEOUT)
    except TimeoutError:
        # The worker may persist its result later, even after the gateway forwards.
        return unknown("enforce_timeout")
    except Exception:
        logger.exception("Could not obtain an enforcement decision")
        return unknown("inspection_failed")
