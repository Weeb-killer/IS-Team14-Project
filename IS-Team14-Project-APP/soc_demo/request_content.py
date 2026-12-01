"""Build a bounded, redacted analyst copy from the gateway's parsed request."""
import json
import logging
import re
import threading
import time
from datetime import timedelta
from io import BytesIO
from urllib.parse import unquote_plus

from django.core.exceptions import SuspiciousOperation
from django.core.files.uploadhandler import MemoryFileUploadHandler
from django.db import DatabaseError, close_old_connections
from django.http.multipartparser import MultiPartParser, MultiPartParserError
from django.utils import timezone

from .models import RequestSnapshot

LIMIT = 32 * 1024
RETENTION = timedelta(days=7)
MASK = "[REDACTED]"
SAFE_HEADERS = {"host", "accept", "accept-language", "accept-encoding", "content-type",
                "content-length", "user-agent", "connection", "cache-control", "origin"}
SECRET = re.compile(r"password|passwd|passphrase|token|secret|authorization|cookie|session|api.?key|credential|csrf|signature|^pwd$|^auth$|^key$", re.I)
logger = logging.getLogger(__name__)


def bounded(text):
    data = text.encode("utf-8", "replace")
    return data[:LIMIT].decode("utf-8", "ignore"), len(data) > LIMIT


def redact_pairs(encoded):
    parts = []
    for part in encoded.split("&"):
        key, sep, value = part.partition("=")
        if sep and SECRET.search(unquote_plus(key)):
            value = MASK
        parts.append(key + sep + value)
    return "&".join(parts)


def redact_json(value):
    if isinstance(value, dict):
        return {key: MASK if SECRET.search(key) else redact_json(child) for key, child in value.items()}
    if isinstance(value, list):
        return [redact_json(child) for child in value]
    return value


def body_preview(data, content_type):
    media = content_type.split(";", 1)[0].strip().lower()
    if not data:
        return "empty", "", False
    try:
        if media == "multipart/form-data":
            meta = {"CONTENT_TYPE": content_type, "CONTENT_LENGTH": str(len(data))}
            fields, files = MultiPartParser(meta, BytesIO(data), [MemoryFileUploadHandler()]).parse()
            uploads = []
            for field, items in files.lists():
                for item in items:
                    uploads.append({"field": field, "filename": item.name, "type": item.content_type, "bytes": item.size})
                    item.close()
            summary = {"fields": {k: MASK if SECRET.search(k) else v for k, v in fields.lists()}, "files": uploads}
            return "multipart", *bounded(json.dumps(summary, ensure_ascii=False, indent=2))
        if media == "application/json" or media.endswith("+json"):
            value = redact_json(json.loads(data))
            return "json", *bounded(json.dumps(value, ensure_ascii=True, allow_nan=False))
        if media == "application/x-www-form-urlencoded":
            return "form", *bounded(redact_pairs(data.decode("utf-8")))
        if media == "text/plain":
            value = data.decode("utf-8")
            # Free text has no reliable field boundaries. Omit credential-like text in full.
            if SECRET.search(value):
                return "withheld", "", False
            return "text", *bounded(value)
    except (ValueError, UnicodeError, RecursionError, SuspiciousOperation, MultiPartParserError):
        return "invalid", "", False
    return "unsupported", "", False


def save_snapshot(event, request):
    headers = []
    content_types = []
    for name, value in request.headers:
        key = name.decode("ascii").lower()
        if key == "content-type":
            content_types.append(value.decode("latin-1"))
        headers.append([key, value.decode("latin-1") if key in SAFE_HEADERS else MASK])
    path, sep, query = request.target.decode("ascii").partition("?")
    target, target_cut = bounded(path + sep + redact_pairs(query))
    if len(content_types) <= 1:
        kind, body, body_cut = body_preview(request.body, next(iter(content_types), ""))
    else:
        kind, body, body_cut = "invalid", "", False
    RequestSnapshot.objects.create(event=event, expires_at=event.received_at + RETENTION, content={
        "target": target, "target_cut": target_cut, "version": request.version,
        "headers": headers, "kind": kind, "body": body, "body_cut": body_cut,
    })


def start_cleanup():
    def run():
        while True:
            try:
                RequestSnapshot.objects.filter(expires_at__lte=timezone.now()).delete()
            except DatabaseError:
                logger.warning("Could not clean expired request snapshots")
            finally:
                close_old_connections()
            time.sleep(300)
    threading.Thread(target=run, name="request-content-cleanup", daemon=True).start()
