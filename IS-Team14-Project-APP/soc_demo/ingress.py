import logging
import time
from ipaddress import ip_address

from django.conf import settings
from django.core.exceptions import DisallowedHost, RequestDataTooBig
from django.db import DatabaseError
from django.http import HttpResponse
from django.utils.html import format_html

from gateway.policy import decision
from gateway.proxy import ProxyResponse, UpstreamFailure, forward
from gateway.request import TARGET, django_request_target, from_django
from .detection import enforcement_model, submit
from .request_content import save_snapshot
from .models import AuditEntry, Block, Event, GatewayMode

logger = logging.getLogger(__name__)


def peer_ip(request):
    try:
        source = ip_address(request.META.get("REMOTE_ADDR", ""))
    except ValueError:
        return None
    return str(getattr(source, "ipv4_mapped", None) or source)


def safe_path(request):
    # Match the encoded path forwarded to the upstream without storing the query.
    path = django_request_target(request).partition("?")[0]
    if not path.startswith("/") or "#" in path or not path.isascii():
        return "(unavailable)"
    if not TARGET.fullmatch(path.encode("ascii")):
        return "(unavailable)"
    return path[:320]


def denied(event_id):
    body = format_html(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><title>Access Denied</title>'
        '<style>body{{background:#10181c;color:#e9f3ee;font:17px system-ui;margin:0;'
        'min-height:100vh;display:grid;place-items:center}}main{{margin:16px;padding:42px;'
        'max-width:480px;border:1px solid #334b43;border-radius:17px;background:#172226}}'
        'h1{{font-size:42px;margin:12px 0}}small{{color:#9badac;overflow-wrap:anywhere}}'
        'strong{{color:#80dbb8}}</style><main><strong>HTTP 403 Forbidden</strong>'
        '<h1>Access Denied</h1><p>Your request could not be accepted. '
        'Contact the site administrator if you need access.</p><small>Request ID {}</small>'
        '</main></html>', event_id,
    )
    return HttpResponse(body, status=403, headers={"Cache-Control": "no-store"})


def ingest(request):
    started = time.monotonic()
    try:
        request.get_host()
    except DisallowedHost:
        return HttpResponse("Invalid host.", status=400)
    source = peer_ip(request)
    try:
        mode = AuditEntry.gateway_mode()
        event = Event.objects.create(
            source_ip=source, method=request.method[:64], path=safe_path(request),
            detector="real", gateway_mode=mode,
        )
    except DatabaseError:
        logger.exception("Could not create request audit record")
        return HttpResponse("Service unavailable.", status=503)

    def finish(response, action, reason, body_bytes=0, skipped=False):
        fields = {
            "action": action, "reason": reason, "http_status": response.status_code,
            "body_bytes": body_bytes, "duration_ms": round((time.monotonic() - started) * 1000),
        }
        if skipped:
            fields["detection_status"] = "skipped"
        try:
            Event.objects.filter(pk=event.pk).update(**fields)
        except DatabaseError:
            logger.exception("Could not finalize request %s", event.pk)
        response["X-Request-ID"] = str(event.pk)
        return response

    try:
        blocked = source and Block.active().filter(source_ip=source).only("created_by_id").first()
    except DatabaseError:
        logger.exception("Could not check the active blocklist")
        return finish(HttpResponse("Service unavailable.", status=503),
                      "error", "blocklist_unavailable", skipped=True)
    if blocked:
        reason = "manual_ip_block" if blocked.created_by_id else "automatic_ip_block"
        return finish(denied(event.pk), "blocked", reason, skipped=True)

    try:
        captured = from_django(request)
        rejection = captured.rejection()
    except RequestDataTooBig:
        return finish(HttpResponse("Request too large.", status=413),
                      "rejected", "body_too_large", skipped=True)
    except (UnicodeError, ValueError, OSError):
        return finish(HttpResponse("Invalid request.", status=400),
                      "rejected", "invalid_request", skipped=True)
    size = len(captured.body)
    if rejection:
        status, reason = rejection
        return finish(HttpResponse("Request rejected.", status=status),
                      "rejected", reason, size, skipped=True)

    try:
        save_snapshot(event, captured)
    except Exception:
        # A preview failure must not interrupt inspection or forwarding.
        logger.warning("Request content unavailable for %s", event.pk)

    pending = None
    try:
        pending = submit(event.pk, captured)
    except DatabaseError:
        logger.exception("Could not schedule detection for %s", event.pk)
    reason = "observe"
    if mode == GatewayMode.ENFORCE:
        model = enforcement_model(pending)
        action, reason, status = decision(model, mode, failure_policy="open")
        if status == 403:
            if source and reason == "model_attack":
                try:
                    Block.block_model_attack(event, model)
                except DatabaseError:
                    logger.exception("Could not automatically block IP for request %s", event.pk)
                    reason = "model_attack_block_write_failed"
            return finish(denied(event.pk), action, reason, size)
        if model.get("error") == "enforce_timeout":
            reason = "enforce_timeout_open"
    try:
        response = ProxyResponse(forward(captured))
    except UpstreamFailure as exc:
        logger.warning("Request %s could not reach upstream %s (%s)", event.pk, settings.GATEWAY_UPSTREAM, exc.reason)
        return finish(HttpResponse("Upstream unavailable.", status=exc.status),
                      "error", exc.reason, size)
    return finish(response, "forwarded", reason, size)
