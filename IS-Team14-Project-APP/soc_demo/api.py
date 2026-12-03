import json
from datetime import timedelta, timezone as utc
from functools import wraps
from ipaddress import ip_address
from pathlib import Path

from django.conf import settings
from django.contrib.auth import authenticate, login, logout
from django.core.paginator import Paginator
from django.db import IntegrityError, transaction
from django.db.models import Avg, Count, Exists, OuterRef, Q, Subquery
from django.db.models.functions import TruncDay, TruncHour, TruncMinute
from django.http import FileResponse, JsonResponse
from django.utils import timezone
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from .models import AuditEntry, Block, DetectionLabel, Event, GatewayMode, RequestSnapshot, Review
from .thresholds import ThresholdConfigurationError, get_thresholds, set_threshold

WEB = Path(__file__).with_name("web")
REQUEST_LOG_CLEAR = "clear_request_log"
REQUESTS_PER_PAGE = 6
SOCKET_IO_PATHS = ("/socket.io", "/socket.io/")
SOCKET_IO_TRAFFIC = Q(path__in=SOCKET_IO_PATHS)
SOCKET_IO_WITHOUT_ALERT_OR_BLOCK = SOCKET_IO_TRAFFIC & ~Q(flagged=True) & ~Q(action="blocked")
WINDOWS = {
    "1h": (timedelta(hours=1), TruncMinute, timedelta(minutes=1)),
    "24h": (timedelta(hours=24), TruncHour, timedelta(hours=1)),
    "7d": (timedelta(days=7), TruncDay, timedelta(days=1)),
}


def error(message, status=400):
    return JsonResponse({"error": message}, status=status)


def role(user):
    if not user.is_authenticated:
        return None
    if user.is_staff:
        return "Admin"
    if user.groups.filter(name="SOC Analysts").exists():
        return "Analyst"
    return None


def protected(view):
    @wraps(view)
    def wrapper(request, *args, **kwargs):
        if not request.user.is_authenticated:
            return error("Sign in to continue.", 401)
        if not role(request.user):
            return error("This account has no SOC access.", 403)
        response = view(request, *args, **kwargs)
        response["Cache-Control"] = "no-store"
        return response
    return wrapper


def data(request):
    try:
        value = json.loads(request.body)
    except (UnicodeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def read_text(values, name, maximum):
    value = values.get(name, "")
    return value.strip() if isinstance(value, str) and len(value) <= maximum else ""


@require_GET
@ensure_csrf_cookie
def dashboard(request):
    return FileResponse((WEB / "index.html").open("rb"), headers={
        "Cache-Control": "no-store",
        "Content-Security-Policy": (
            "default-src 'self'; img-src 'self' data:; object-src 'none'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        ),
        "X-Frame-Options": "DENY",
    }, content_type="text/html; charset=utf-8")


@require_GET
def assets(request, name):
    types = {"app.js": "text/javascript", "style.css": "text/css"}
    if name not in types:
        return error("Asset not found.", 404)
    return FileResponse((WEB / name).open("rb"), content_type=types[name])


def session_info(user):
    user_role = role(user)
    return {"user": user.get_username(), "role": user_role} if user_role else None


@require_GET
@ensure_csrf_cookie
def session(request):
    return JsonResponse({"account": session_info(request.user)}, headers={"Cache-Control": "no-store"})


@require_POST
def sign_in(request):
    values = data(request)
    name = read_text(values, "username", 150)
    password = values.get("password")
    if not name or not isinstance(password, str) or len(password) > 256:
        return error("Enter a valid username and password.")
    user = authenticate(request, username=name, password=password)
    if user is None or not role(user):
        return error("Username or password is incorrect.", 401)
    login(request, user)
    return JsonResponse({"account": session_info(user)}, headers={"Cache-Control": "no-store"})


@require_POST
@protected
def sign_out(request):
    logout(request)
    return JsonResponse({"account": None})


@require_POST
@protected
def set_gateway_mode(request):
    if not request.user.is_staff:
        return error("Only admins can change the gateway mode.", 403)
    mode = data(request).get("mode")
    if mode not in GatewayMode.values:
        return error("Choose Observe or Enforce.")
    with transaction.atomic():
        if AuditEntry.gateway_mode() != mode:
            AuditEntry.objects.create(
                actor=request.user, action=AuditEntry.GATEWAY_MODE_CHANGE, target=mode,
            )
    return JsonResponse({"mode": mode})


@require_http_methods(["GET", "POST"])
@protected
def secbert_thresholds(request):
    if not request.user.is_staff:
        return error("Only admins can manage SecBERT thresholds.", 403)
    try:
        if request.method == "POST":
            values = data(request)
            updated = set_threshold(values.get("label"), values.get("percent"))
        else:
            updated = get_thresholds()
    except ValueError as exc:
        return error(str(exc))
    except ThresholdConfigurationError as exc:
        return error(str(exc), 503)
    return JsonResponse({"thresholds": [
        {"label": label, "percent": round(value * 100, 5)} for label, value in updated.items()
    ]})


def event_base():
    latest = Review.objects.filter(event=OuterRef("pk")).order_by("-created_at", "-pk")
    return Event.objects.annotate(
        verdict=Subquery(latest.values("verdict")[:1]),
        reviewed=Exists(latest),
    )


def event_data(event):
    return {
        "id": event.id, "received": event.received_at, "ip": event.source_ip, "method": event.method,
        "path": event.path, "body_bytes": event.body_bytes, "action": event.action,
        "reason": event.reason, "http": event.http_status, "ms": event.duration_ms,
        "detector": event.detector, "detection": event.detection_status, "flagged": event.flagged,
        "verdict": event.verdict, "gateway_mode": event.gateway_mode,
        "traffic": "socketio" if event.path in SOCKET_IO_PATHS else "http",
        "labels": [label.label for label in event.labels.all()],
    }


def time_scope(request):
    return WINDOWS.get(request.GET.get("period"), WINDOWS["24h"])


def last_log_clear():
    return (
        AuditEntry.objects.filter(action=REQUEST_LOG_CLEAR)
        .order_by("-created_at", "-pk")
        .values_list("created_at", flat=True)
        .first()
    )


def request_window(start, cleared_at=None):
    window = Q(received_at__gte=start)
    if cleared_at:
        window &= Q(received_at__gt=cleared_at)
    return window


@require_GET
@protected
def overview(request):
    period, bucket, step = time_scope(request)
    now = timezone.now()
    start = now - period
    cleared_at = last_log_clear()
    rows = event_base().filter(request_window(start, cleared_at))
    totals = rows.aggregate(
        requests=Count("id"), alerts=Count("id", filter=Q(flagged=True)),
        blocked=Count("id", filter=Q(action="blocked")), pending=Count("id", filter=Q(flagged=True, reviewed=False)),
        unresolved=Count("id", filter=Q(detection_status__in=["unknown", "skipped", "disabled"], action="forwarded")),
        average_ms=Avg("duration_ms", filter=Q(action="forwarded")),
    )
    breakdown = rows.values("detector").annotate(requests=Count("id"))
    points = {
        row["time"]: {"requests": row["requests"], "alerts": row["alerts"]}
        for row in rows.annotate(time=bucket("received_at", tzinfo=utc.utc)).values("time").annotate(
            requests=Count("id"), alerts=Count("id", filter=Q(flagged=True))
        )
    }
    current = start.replace(second=0, microsecond=0)
    if bucket is not TruncMinute:
        current = current.replace(minute=0)
    if bucket is TruncDay:
        current = current.replace(hour=0)
    timeline = []
    while current <= now:
        timeline.append({
            "time": current, **points.get(current, {"requests": 0, "alerts": 0}),
        })
        current += step
    categories = DetectionLabel.objects.filter(event__in=rows.values("pk")).values(
        "label", "event__detector"
    ).annotate(count=Count("id")).order_by("-count", "label")[:8]
    return JsonResponse({
        "detector": settings.RUN_MODE, "mode": AuditEntry.gateway_mode(), "totals": totals,
        "cleared_at": cleared_at,
        "timeline": timeline, "categories": list(categories), "breakdown": list(breakdown),
        "recent": [
            event_data(e)
            for e in rows.exclude(SOCKET_IO_WITHOUT_ALERT_OR_BLOCK)
            .prefetch_related("labels").order_by("-received_at", "-id")[:6]
        ],
        "gateway": "http://127.0.0.1:18080", "active_blocks": Block.active(now).count(),
    })


@require_GET
@protected
def events(request):
    period, _, _ = time_scope(request)
    cleared_at = last_log_clear()
    history = request.GET.get("scope") == "history"
    rows = event_base().filter(request_window(timezone.now() - period, None if history else cleared_at))
    query = request.GET.get("q", "").strip()[:160]
    if query:
        lookup = Q(path__icontains=query) | Q(method__iexact=query)
        try:
            lookup |= Q(source_ip=str(ip_address(query)))
        except ValueError:
            pass
        rows = rows.filter(lookup)
    if ip := request.GET.get("ip"):
        try:
            rows = rows.filter(source_ip=str(ip_address(ip)))
        except ValueError:
            return error("Enter a complete IPv4 or IPv6 address.")
    if label := request.GET.get("label", "")[:128]:
        rows = rows.filter(labels__label=label)
    if verdict := request.GET.get("review"):
        if verdict == "pending":
            rows = rows.filter(flagged=True, reviewed=False)
        elif verdict in Review.Verdict.values:
            rows = rows.filter(verdict=verdict)
    if request.GET.get("alert") == "1":
        rows = rows.filter(flagged=True)
    if action := request.GET.get("action"):
        rows = rows.filter(action=action)
    hidden_socket_io = 0
    traffic = request.GET.get("traffic", "all")
    if traffic == "triage":
        hidden_socket_io = rows.filter(SOCKET_IO_WITHOUT_ALERT_OR_BLOCK).count()
        rows = rows.exclude(SOCKET_IO_WITHOUT_ALERT_OR_BLOCK)
    elif traffic == "socketio":
        rows = rows.filter(SOCKET_IO_TRAFFIC)
    page = Paginator(
        rows.prefetch_related("labels").order_by("-received_at", "-id"), REQUESTS_PER_PAGE,
    ).get_page(request.GET.get("page", "1"))
    labels = list(DetectionLabel.objects.order_by("label").values_list("label", flat=True).distinct())
    return JsonResponse({
        "results": [event_data(e) for e in page], "page": page.number,
        "pages": page.paginator.num_pages, "count": page.paginator.count, "labels": labels,
        "cleared_at": cleared_at, "history": history, "hidden_socket_io": hidden_socket_io,
    })


@require_POST
@protected
def clear_events(request):
    if not request.user.is_staff:
        return error("Only admins can clear the request log.", 403)
    entry = AuditEntry.objects.create(
        actor=request.user, action=REQUEST_LOG_CLEAR, target="request_log"
    )
    return JsonResponse({"cleared_at": entry.created_at})


@require_GET
@protected
def event_detail(request, event_id):
    event = event_base().prefetch_related("labels").filter(pk=event_id).first()
    if not event:
        return error("Request not found.", 404)
    reviews = list(event.reviews.order_by("-created_at", "-pk").values(
        "verdict", "notes", "created_at", "analyst__username",
    ))
    content = RequestSnapshot.objects.filter(event=event, expires_at__gt=timezone.now()).values_list(
        "content", flat=True
    ).first()
    return JsonResponse({"event": event_data(event), "evidence": event.evidence,
                         "reviews": reviews, "request_content": content})


@require_POST
@protected
def review(request, event_id):
    event = Event.objects.filter(pk=event_id).first()
    if not event:
        return error("Request not found.", 404)
    values = data(request)
    verdict = values.get("verdict")
    notes = values.get("notes", "")
    if verdict not in Review.Verdict.values or not isinstance(notes, str) or len(notes) > 1000:
        return error("Select a review verdict and keep notes within 1,000 characters.")
    if event.action == "processing" or event.detection_status == "pending":
        return error("Wait for the request and detection to finish before reviewing.", 409)
    if verdict == Review.Verdict.FALSE_POSITIVE and not event.flagged:
        return error("False positive requires an existing alert.", 409)
    with transaction.atomic():
        Review.objects.create(event=event, analyst=request.user, verdict=verdict, notes=notes.strip())
        AuditEntry.objects.create(actor=request.user, action="review", target=str(event.pk))
    return JsonResponse({"saved": True}, status=201)


def block_data(block, now):
    status = "revoked" if block.revoked_at else "expired"
    if not block.revoked_at and not block.superseded and block.expires_at > now:
        status = "active"
    return {
        "id": block.pk, "ip": block.source_ip, "reason": block.reason, "status": status,
        "created": block.created_at, "expires": block.expires_at,
        "revoked": block.revoked_at, "by": block.created_by.get_username() if block.created_by_id else "SecBERT (automatic)",
        "request_id": block.related_event_id,
    }


@require_http_methods(["GET", "POST"])
@protected
def blocks(request):
    now = timezone.now()
    if request.method == "GET":
        rows = Block.objects.select_related("created_by").order_by("-created_at", "-pk")
        page = Paginator(rows, 25).get_page(request.GET.get("page"))
        return JsonResponse({
            "results": [block_data(b, now) for b in page], "active": Block.active(now).count(),
            "page": page.number, "pages": page.paginator.num_pages,
        })
    if not request.user.is_staff:
        return error("Only admins can block an IP.", 403)
    values = data(request)
    try:
        source = ip_address(read_text(values, "ip", 45))
        ip = str(getattr(source, "ipv4_mapped", None) or source)
    except ValueError:
        return error("Enter a complete IPv4 or IPv6 address.")
    reason = read_text(values, "reason", 240)
    minutes = values.get("minutes")
    if type(minutes) is not int or not 1 <= minutes <= 1440 or not reason:
        return error("Set a reason and a duration between 1 and 1,440 minutes.")
    event_id = read_text(values, "request_id", 36)
    event = None
    if event_id:
        from uuid import UUID
        try:
            event = Event.objects.filter(pk=UUID(event_id), source_ip=ip).first()
        except ValueError:
            pass
        if not event:
            return error("The request ID must belong to the IP being blocked.")
    try:
        with transaction.atomic():
            Block.objects.filter(source_ip=ip, revoked_at__isnull=True, expires_at__lte=now).update(
                superseded=True
            )
            block = Block.objects.create(
                source_ip=ip, reason=reason, created_by=request.user, related_event=event,
                expires_at=now + timedelta(minutes=minutes),
            )
            AuditEntry.objects.create(actor=request.user, action="block", target=str(block.pk))
    except IntegrityError:
        return error("This IP already has an active block.", 409)
    return JsonResponse(block_data(block, now), status=201)


@require_POST
@protected
def revoke(request, block_id):
    if not request.user.is_staff:
        return error("Only admins can unblock an IP.", 403)
    with transaction.atomic():
        if not Block.active().filter(pk=block_id).update(revoked_at=timezone.now()):
            return error("No active block found.", 404)
        AuditEntry.objects.create(actor=request.user, action="unblock", target=str(block_id))
    return JsonResponse({"revoked": True})
