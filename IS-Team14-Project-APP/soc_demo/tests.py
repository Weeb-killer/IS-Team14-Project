import json
from concurrent.futures import Future
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from django.contrib.auth.models import Group, User
from django.test import Client, SimpleTestCase, TestCase, override_settings
from django.utils import timezone

from gateway.proxy import UpstreamFailure, UpstreamResponse

from .detection import apply_demo_threshold, capacity, detect, verify_model
from .models import AuditEntry, Block, Event, RequestSnapshot, Review
from .request_content import body_preview
from .run_local import require_upstream


class StartupTest(SimpleTestCase):
    @override_settings(SQL_INJECTION_THRESHOLD=0.95)
    def test_sql_threshold_controls_alert_and_block(self):
        for probability, active in [(0.918, False), (0.94999, False), (0.95, True)]:
            score = {"label": "sql_injection", "threshold": 0.75, "probability": probability, "active": True}
            result = apply_demo_threshold({"status": "complete", "scores": [score], "would_block": True})
            self.assertEqual(result["would_block"], active)
            self.assertEqual(result["scores"][0], {**score, "active": active, "threshold": 0.95,
                                                   "checkpoint_threshold": 0.75})

    def test_unavailable_upstream_reports_the_failing_address(self):
        with patch("soc_demo.run_local.socket.create_connection", side_effect=ConnectionRefusedError) as connect:
            with self.assertRaisesRegex(SystemExit, "Cannot connect to upstream http://127.0.0.1:3000"):
                require_upstream("http://127.0.0.1:3000")
        connect.assert_called_once_with(("127.0.0.1", 3000), timeout=2)


class LocalSOCTest(TestCase):
    def setUp(self):
        self.inspectors = Mock()
        self.inspectors.inspect.side_effect = self.fixture_detection
        self.inspector_patch = patch("soc_demo.detection.get_inspectors", return_value=self.inspectors)
        self.inspector_patch.start()
        self.addCleanup(self.inspector_patch.stop)
        self.client_csrf = Client(enforce_csrf_checks=True, HTTP_HOST="localhost")
        self.ingress = Client(HTTP_HOST="127.0.0.1", REMOTE_ADDR="127.0.0.2")
        self.admin = User.objects.create_user("admin", password="a-long-test-password", is_staff=True)
        self.analyst = User.objects.create_user("analyst", password="b-long-test-password")
        self.analyst.groups.add(Group.objects.create(name="SOC Analysts"))

    @staticmethod
    def fixture_detection(request):
        active = request.target.partition(b"?")[0] == b"/demo/alert"
        return ({"status": "complete", "would_block": active, "scores": [
            {"label": label, "probability": 0.9 if active else 0.1,
             "threshold": 0.5, "active": active}
            for label in ("sql_injection", "protocol_manipulation")
        ]}, {"status": "unknown", "error": "not_configured", "would_block": None})

    def api_login(self, name, password):
        bootstrap = self.client_csrf.get("/api/session")
        token = bootstrap.cookies["team14_soc_csrf"].value
        response = self.client_csrf.post(
            "/api/login", {"username": name, "password": password}, content_type="application/json",
            HTTP_X_CSRFTOKEN=token,
        )
        self.assertEqual(response.status_code, 200)
        return response.json()["account"]["role"]

    def api_post(self, path, body):
        token = self.client_csrf.cookies["team14_soc_csrf"].value
        return self.client_csrf.post(
            path, body, content_type="application/json", HTTP_X_CSRFTOKEN=token,
        )

    def configure_threshold_fixture(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        state_dir = Path(temporary.name)
        threshold_settings = self.settings(STATE_DIR=state_dir, SQL_INJECTION_THRESHOLD=0.95)
        defaults = patch(
            "soc_demo.thresholds._checkpoint_thresholds",
            return_value={"sql_injection": 0.95, "protocol_manipulation": 0.5},
        )
        threshold_settings.enable()
        self.addCleanup(threshold_settings.disable)
        defaults.start()
        self.addCleanup(defaults.stop)
        return state_dir / "secbert-thresholds.json"

    @staticmethod
    def complete_detection(worker, *args):
        result = Future()
        result.set_result(worker(*args))
        return result

    def observe(self, event_id, request):
        capacity.acquire()
        return self.complete_detection(detect, event_id, request)

    @override_settings(ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"])
    def test_ingress_post_and_model_detection(self):
        response_from_website = UpstreamResponse(201, [(b"Content-Type", b"text/plain")], b"ok")
        with patch("soc_demo.ingress.forward", return_value=response_from_website) as forward:
            with patch("soc_demo.ingress.submit", side_effect=self.observe):
                result = self.ingress.post(
                    "/demo/alert?discard=private-example", b"hello", content_type="text/plain",
                    HTTP_X_FORWARDED_FOR="192.0.2.56",
                )
        self.assertEqual(result.status_code, 201)
        self.assertEqual(result.content, b"ok")
        forwarded = forward.call_args.args[0]
        self.assertEqual(forwarded.method, b"POST")
        self.assertEqual(forwarded.body, b"hello")
        self.assertEqual(forwarded.target, b"/demo/alert?discard=private-example")
        event = Event.objects.get(pk=result.headers["X-Request-ID"])
        self.assertEqual(event.source_ip, "127.0.0.2")
        self.assertEqual(event.path, "/demo/alert")
        self.assertEqual(event.action, "forwarded")
        self.assertEqual(event.detector, "real")
        self.assertTrue(event.flagged)
        self.assertEqual(list(event.labels.values_list("label", flat=True)), ["protocol_manipulation"])
        self.assertNotIn("private-example", str(event.evidence))

    @override_settings(ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"])
    def test_website_get_timeout_records_error(self):
        with patch("soc_demo.ingress.submit"), patch("soc_demo.ingress.forward", side_effect=UpstreamFailure("upstream_timeout", 504)):
            result = self.ingress.get("/demo/health")
        event = Event.objects.get(pk=result.headers["X-Request-ID"])
        self.assertEqual((result.status_code, event.action, event.detection_status), (504, "error", "pending"))

    def test_get_and_post_record_encoded_upstream_paths(self):
        self.api_login("analyst", "b-long-test-password")
        fixtures = (
            ("GET", "/assets/images/apple%20juice.webp?cache=123", "/assets/images/apple%20juice.webp"),
            ("POST", "/api/BasketItems?session=private", "/api/BasketItems"),
        )
        with self.settings(
            ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"],
        ):
            with patch("soc_demo.ingress.submit"), patch("soc_demo.ingress.forward", return_value=UpstreamResponse(200, [], b"ok")) as forward:
                for method, target, path in fixtures:
                    result = self.ingress.generic(
                        method, path, data=b"test body" if method == "POST" else b"",
                        content_type="text/plain", REQUEST_URI=target,
                    )
                    self.assertEqual(result.status_code, 200)
                    self.assertEqual(forward.call_args.args[0].target, target.encode("ascii"))
                    event = Event.objects.get(pk=result.headers["X-Request-ID"])
                    self.assertEqual((event.method, event.path), (method, path))
                    preview = event.requestsnapshot.content
                    if method == "GET":
                        self.assertEqual(preview["target"], target)
                        self.assertEqual(preview["kind"], "empty")
                    else:
                        self.assertEqual(preview["target"], path + "?session=[REDACTED]")
                        self.assertEqual(preview["body"], "test body")
        results = self.client_csrf.get("/api/events", {"q": "BasketItems"}).json()["results"]
        self.assertEqual([(item["method"], item["path"]) for item in results], [("POST", "/api/BasketItems")])

    def test_preview_privacy_and_expiry(self):
        with (
            self.settings(ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"]),
            patch("soc_demo.ingress.submit"),
            patch("soc_demo.ingress.forward", return_value=UpstreamResponse(200, [], b"ok")),
        ):
            response = self.ingress.post("/demo/message?x=1&x=2", b"message=demo%20one&p%61ssword=canary",
                content_type="application/x-www-form-urlencoded", HTTP_AUTHORIZATION="Bearer canary")
        event_id = response.headers["X-Request-ID"]
        path = "/api/events/" + event_id
        self.assertEqual(self.client_csrf.get(path).status_code, 401)
        self.api_login("analyst", "b-long-test-password")
        preview = self.client_csrf.get(path).json()["request_content"]
        self.assertNotIn("canary", str(preview))
        self.assertEqual(preview["body"], "message=demo%20one&p%61ssword=[REDACTED]")
        self.assertEqual(preview["target"], "/demo/message?x=1&x=2")
        RequestSnapshot.objects.filter(event_id=event_id).update(expires_at=timezone.now())
        self.assertIsNone(self.client_csrf.get(path).json()["request_content"])
        self.assertEqual(body_preview(b'{"auth":{"token":"canary"}}', "application/json")[1],
                         '{"auth": "[REDACTED]"}')
        self.assertEqual(body_preview(b"x" * 33000, "text/plain"), ("text", "x" * 32768, True))

    @override_settings(ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"])
    def test_request_path_is_bounded_when_upstream_fails(self):
        path = "/" + "a" * 350
        with patch("soc_demo.ingress.submit"), patch("soc_demo.ingress.forward", side_effect=UpstreamFailure("upstream_error")):
            result = self.ingress.get(path, {"query": "private"})
        self.assertEqual(result.status_code, 502)
        event = Event.objects.get(pk=result.headers["X-Request-ID"])
        self.assertEqual(event.path, path[:320])

    def test_auth_review_history_and_overview(self):
        self.assertEqual(self.client_csrf.get("/api/events").status_code, 401)
        self.assertEqual(self.client_csrf.post("/api/login").status_code, 403)
        self.assertEqual(self.api_login("analyst", "b-long-test-password"), "Analyst")
        event = Event.objects.create(
            path="/demo/alert", method="GET", action="forwarded", detector="real",
            detection_status="complete", flagged=True, evidence={"model": {"status": "complete"}},
        )
        for verdict in ("confirmed_attack", "false_positive"):
            result = self.api_post(f"/api/events/{event.pk}/reviews", {"verdict": verdict, "notes": "local test"})
            self.assertEqual(result.status_code, 201)
        detail = self.client_csrf.get(f"/api/events/{event.pk}").json()
        self.assertEqual([r["verdict"] for r in detail["reviews"]], ["false_positive", "confirmed_attack"])
        self.assertEqual(detail["evidence"], event.evidence)
        overview = self.client_csrf.get("/api/overview?period=1h").json()
        self.assertEqual(overview["totals"]["alerts"], 1)
        self.assertEqual(overview["totals"]["pending"], 0)
        self.assertEqual(overview["breakdown"][0]["detector"], "real")
        self.assertEqual(self.client_csrf.get("/api/events?review=false_positive").json()["count"], 1)
        self.assertEqual(self.api_post("/api/blocks", {"ip": "127.0.0.2", "reason": "test", "minutes": 10}).status_code, 403)

    def test_gateway_mode_switch_changes_forwarding(self):
        self.api_login("admin", "a-long-test-password")
        self.assertEqual(self.client_csrf.get("/api/overview").json()["mode"], "observe")
        upstream = UpstreamResponse(200, [], b"ok")
        with self.settings(ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"]):
            with patch("soc_demo.ingress.forward", return_value=upstream) as forward:
                with patch("soc_demo.ingress.submit", side_effect=self.observe):
                    observed = self.ingress.get("/demo/alert")
            forward.assert_called_once()
        self.assertEqual(observed.status_code, 200)
        observed_event = Event.objects.get(pk=observed.headers["X-Request-ID"])
        self.assertTrue(observed_event.flagged)
        self.assertEqual(observed_event.gateway_mode, "observe")
        self.assertFalse(Block.active().exists())

        self.assertEqual(self.api_post("/api/gateway-mode", {"mode": "enforce"}).json()["mode"], "enforce")
        self.assertEqual(self.client_csrf.get("/api/overview").json()["mode"], "enforce")
        with self.settings(ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"]):
            with patch("soc_demo.ingress.forward", return_value=upstream) as forward:
                with patch("soc_demo.ingress.submit", side_effect=self.observe):
                    denied = self.ingress.get("/demo/alert")
                    forward.assert_not_called()
                    following = self.ingress.get("/demo/health")
                    forward.assert_not_called()
        self.assertEqual((denied.status_code, following.status_code), (403, 403))
        self.assertEqual(Event.objects.get(pk=following.headers["X-Request-ID"]).reason, "automatic_ip_block")
        listing = self.client_csrf.get("/api/blocks").json()
        self.assertEqual(listing["active"], 1)
        block = listing["results"][0]
        self.assertEqual(block["by"], "SecBERT (automatic)")
        self.assertEqual(block["request_id"], denied.headers["X-Request-ID"])
        self.assertEqual(AuditEntry.objects.filter(action="auto_block").count(), 1)
        self.assertEqual(self.api_post(f"/api/blocks/{block['id']}/revoke", {}).status_code, 200)
        with self.settings(ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"]):
            with patch("soc_demo.ingress.forward", return_value=upstream), patch("soc_demo.ingress.submit", side_effect=self.observe):
                self.assertEqual(self.ingress.get("/demo/health").status_code, 200)
        blocked = Event.objects.get(pk=denied.headers["X-Request-ID"])
        self.assertEqual((blocked.gateway_mode, blocked.action, blocked.reason), ("enforce", "blocked", "model_attack"))
        self.assertEqual(blocked.evidence["model"]["status"], "complete")
        self.assertEqual(self.api_post("/api/gateway-mode", {"mode": "observe"}).json()["mode"], "observe")
        self.assertEqual(AuditEntry.gateway_mode(), "observe")
        self.assertEqual(AuditEntry.objects.filter(action=AuditEntry.GATEWAY_MODE_CHANGE).count(), 2)

    @override_settings(
        ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"],
        ENFORCE_TIMEOUT=0.01,
    )
    def test_enforce_timeout_forwards_request(self):
        AuditEntry.objects.create(actor=self.admin, action=AuditEntry.GATEWAY_MODE_CHANGE, target="enforce")
        with patch("soc_demo.ingress.submit", return_value=Future()):
            with patch("soc_demo.ingress.forward", return_value=UpstreamResponse(200, [], b"ok")) as forward:
                response = self.ingress.get("/demo/alert")
        forward.assert_called_once()
        event = Event.objects.get(pk=response.headers["X-Request-ID"])
        self.assertEqual((response.status_code, event.reason), (200, "enforce_timeout_open"))

    def test_gateway_mode_requires_admin_and_csrf(self):
        self.api_login("analyst", "b-long-test-password")
        self.assertEqual(self.api_post("/api/gateway-mode", {"mode": "enforce"}).status_code, 403)
        self.api_login("admin", "a-long-test-password")
        self.assertEqual(self.client_csrf.post("/api/gateway-mode").status_code, 403)
        self.assertEqual(self.api_post("/api/gateway-mode", {"mode": "invalid"}).status_code, 400)
        self.assertFalse(AuditEntry.objects.filter(action=AuditEntry.GATEWAY_MODE_CHANGE).exists())

    def test_threshold_settings_require_admin_and_persist_valid_changes(self):
        threshold_file = self.configure_threshold_fixture()
        path = "/api/thresholds"
        label = "protocol_manipulation"
        update = {"label": label, "percent": 60}
        self.assertEqual(self.client_csrf.get(path).status_code, 401)
        self.api_login("analyst", "b-long-test-password")
        self.assertEqual(self.client_csrf.get(path).status_code, 403)
        self.assertEqual(self.api_post(path, update).status_code, 403)
        self.api_login("admin", "a-long-test-password")
        self.assertEqual(self.client_csrf.post(path, update, content_type="application/json").status_code, 403)
        defaults = self.client_csrf.get(path)
        self.assertEqual(defaults.status_code, 200)
        self.assertEqual(defaults.json()["thresholds"], [
            {"label": "sql_injection", "percent": 95},
            {"label": label, "percent": 50},
        ])
        self.assertEqual(self.api_post(path, {"label": "unknown", "percent": 60}).status_code, 400)
        for invalid in (-5, 105, 57, "60", True):
            with self.subTest(percent=invalid):
                self.assertEqual(self.api_post(path, {"label": label, "percent": invalid}).status_code, 400)
        self.assertFalse(threshold_file.exists())

        saved = self.api_post(path, update)
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(self.api_post(path, {"label": "sql_injection", "percent": 85}).status_code, 200)
        self.assertEqual(json.loads(threshold_file.read_text(encoding="utf-8")), {
            label: 60, "sql_injection": 85,
        })
        self.assertEqual(self.client_csrf.get(path).json()["thresholds"], [
            {"label": "sql_injection", "percent": 85},
            {"label": label, "percent": 60},
        ])

    def test_saved_threshold_applies_to_next_gateway_request(self):
        self.configure_threshold_fixture()
        self.api_login("admin", "a-long-test-password")
        self.assertEqual(self.api_post("/api/gateway-mode", {"mode": "enforce"}).status_code, 200)
        upstream = UpstreamResponse(200, [], b"ok")
        with (
            self.settings(ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"]),
            patch("soc_demo.ingress.forward", return_value=upstream) as forward,
            patch("soc_demo.detection.executor.submit", side_effect=self.complete_detection),
        ):
            before = self.ingress.get("/demo/health")
        self.assertEqual(before.status_code, 200)
        forward.assert_called_once()

        response = self.api_post("/api/thresholds", {"label": "protocol_manipulation", "percent": 10})
        self.assertEqual(response.status_code, 200)
        with (
            self.settings(ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"]),
            patch("soc_demo.ingress.forward", return_value=upstream) as forward,
            patch("soc_demo.detection.executor.submit", side_effect=self.complete_detection),
        ):
            after = self.ingress.get("/demo/health")
        self.assertEqual(after.status_code, 403)
        forward.assert_not_called()

        previous_event = Event.objects.get(pk=before.headers["X-Request-ID"])
        latest_event = Event.objects.get(pk=after.headers["X-Request-ID"])
        latest_scores = {score["label"]: score for score in latest_event.evidence["model"]["scores"]}
        self.assertFalse(previous_event.flagged)
        self.assertTrue(latest_event.flagged)
        self.assertEqual(list(latest_event.labels.values_list("label", flat=True)), ["protocol_manipulation"])
        self.assertEqual(latest_scores["sql_injection"]["threshold"], 0.95)
        self.assertEqual(latest_scores["protocol_manipulation"]["threshold"], 0.1)
        self.assertTrue(Block.active().filter(related_event=latest_event, source_ip="127.0.0.2").exists())

    def test_block_reaches_ingress_and_is_revocable(self):
        self.assertEqual(self.api_login("admin", "a-long-test-password"), "Admin")
        body = {"ip": "127.0.0.2", "reason": "test", "minutes": 10}
        blocked = self.api_post("/api/blocks", body)
        self.assertEqual(blocked.status_code, 201)
        self.assertEqual(self.api_post("/api/blocks", body).status_code, 409)
        with self.settings(ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"]):
            with patch("soc_demo.ingress.forward") as forward:
                response = self.ingress.get("/demo/health", HTTP_X_FORWARDED_FOR="192.0.2.56")
                forward.assert_not_called()
            self.assertEqual(response.status_code, 403)
            self.assertContains(response, "Access Denied", status_code=403)
        block = blocked.json()["id"]
        self.assertEqual(self.api_post(f"/api/blocks/{block}/revoke", {}).status_code, 200)
        with self.settings(ROOT_URLCONF="soc_demo.ingress_urls", ALLOWED_HOSTS=["127.0.0.1"]):
            with patch("soc_demo.ingress.submit"), patch("soc_demo.ingress.forward", return_value=UpstreamResponse(200, [], b"ok")) as forward:
                response = self.ingress.get("/demo/health")
                forward.assert_called_once()
            self.assertEqual(response.status_code, 200)
        self.assertEqual(AuditEntry.objects.filter(action__in=["block", "unblock"]).count(), 2)

    def test_clear_live_request_log_preserves_history_and_new_requests(self):
        self.api_login("admin", "a-long-test-password")
        previous = Event.objects.create(
            method="GET", path="/demo/health", detector="real", source_ip="127.0.0.2",
            action="forwarded", detection_status="complete", flagged=True,
        )
        previous.labels.create(label="protocol_manipulation")
        Review.objects.create(event=previous, analyst=self.analyst, verdict=Review.Verdict.FALSE_POSITIVE)
        block = Block.objects.create(
            source_ip=previous.source_ip, reason="test", created_by=self.admin,
            related_event=previous, expires_at=timezone.now() + timedelta(minutes=5),
        )
        self.assertEqual(self.client_csrf.get("/api/events").json()["count"], 1)
        self.assertEqual(self.api_post("/api/events/clear", {}).status_code, 200)
        self.assertEqual(self.client_csrf.get("/api/events").json()["count"], 0)
        overview = self.client_csrf.get("/api/overview").json()
        self.assertEqual(overview["totals"]["requests"], 0)
        self.assertEqual(overview["recent"], [])
        self.assertEqual(overview["categories"], [])
        self.assertEqual(overview["active_blocks"], 1)
        self.assertEqual(sum(p["requests"] for p in overview["timeline"]), 0)
        current = Event.objects.create(
            method="POST", path="/demo/message", detector="real", detection_status="pending",
        )
        live = self.client_csrf.get("/api/events").json()
        current.labels.create(label="code_injection")
        for period in ("1h", "24h", "7d"):
            overview = self.client_csrf.get("/api/overview", {"period": period}).json()
            self.assertEqual(overview["cleared_at"], live["cleared_at"])
            self.assertEqual(overview["totals"]["requests"], 1)
            self.assertEqual(sum(p["requests"] for p in overview["timeline"]), 1)
            self.assertEqual([c["label"] for c in overview["categories"]], ["code_injection"])
            self.assertEqual([e["id"] for e in overview["recent"]], [str(current.pk)])
        history = self.client_csrf.get("/api/events?scope=history").json()
        self.assertEqual([e["id"] for e in live["results"]], [str(current.pk)])
        self.assertEqual([e["id"] for e in history["results"]], [str(current.pk), str(previous.pk)])
        detail = self.client_csrf.get(f"/api/events/{previous.pk}").json()
        self.assertEqual(detail["reviews"][0]["verdict"], Review.Verdict.FALSE_POSITIVE)
        self.assertEqual(detail["event"]["labels"], ["protocol_manipulation"])
        self.assertEqual(Block.active().get(pk=block.pk).related_event_id, previous.pk)
        self.assertEqual(AuditEntry.objects.get(action="clear_request_log").actor, self.admin)

    def test_clear_request_log_requires_admin_and_csrf(self):
        self.api_login("analyst", "b-long-test-password")
        self.assertEqual(self.api_post("/api/events/clear", {}).status_code, 403)
        self.api_login("admin", "a-long-test-password")
        self.assertEqual(self.client_csrf.get("/api/events/clear").status_code, 405)
        self.assertEqual(self.client_csrf.post("/api/events/clear").status_code, 403)
        self.assertFalse(AuditEntry.objects.filter(action="clear_request_log").exists())

    def test_request_log_limits_each_page_to_six_requests(self):
        self.api_login("analyst", "b-long-test-password")
        now = timezone.now()
        requests = Event.objects.bulk_create([
            Event(method="GET", path="/demo/health", detector="real",
                  received_at=now - timedelta(seconds=i))
            for i in range(13)
        ])
        for number, start, end in ((1, 0, 6), (2, 6, 12), (3, 12, 13)):
            page = self.client_csrf.get("/api/events", {"page": number}).json()
            self.assertEqual((page["page"], page["pages"], page["count"]), (number, 3, 13))
            self.assertEqual(
                [entry["id"] for entry in page["results"]],
                [str(event.pk) for event in requests[start:end]],
            )

    def test_traffic_filter_preserves_alerts_and_blocked_socket_io_requests(self):
        self.api_login("analyst", "b-long-test-password")
        app_request, poll, timeout, upgrade, alert, blocked = Event.objects.bulk_create([
            Event(path="/api/Products", method="GET", detector="real", action="forwarded"),
            Event(path="/socket.io/", method="GET", detector="real", action="forwarded", flagged=False),
            Event(path="/socket.io/", method="GET", detector="real", action="error", http_status=504),
            Event(path="/socket.io", method="GET", detector="real", action="rejected", http_status=400),
            Event(path="/socket.io/", method="POST", detector="real", action="forwarded", flagged=True),
            Event(path="/socket.io/", method="POST", detector="real", action="blocked"),
        ])

        triage = self.client_csrf.get("/api/events", {"traffic": "triage"}).json()
        self.assertEqual(triage["hidden_socket_io"], 3)
        self.assertEqual(triage["count"], 3)
        self.assertEqual(
            {entry["id"]: entry["traffic"] for entry in triage["results"]},
            {str(app_request.pk): "http", str(alert.pk): "socketio", str(blocked.pk): "socketio"},
        )
        socket_io = self.client_csrf.get("/api/events", {"traffic": "socketio"}).json()
        self.assertEqual(
            {entry["id"] for entry in socket_io["results"]},
            {str(event.pk) for event in (poll, timeout, upgrade, alert, blocked)},
        )
        self.assertEqual(self.client_csrf.get("/api/events", {"traffic": "all"}).json()["count"], 6)
        overview = self.client_csrf.get("/api/overview").json()
        self.assertEqual(overview["totals"]["requests"], 6)
        self.assertEqual({event["id"] for event in overview["recent"]},
                         {str(app_request.pk), str(alert.pk), str(blocked.pk)})

    def test_expired_block_and_replacement(self):
        self.api_login("admin", "a-long-test-password")
        expired = Block.objects.create(
            source_ip="127.0.0.2", reason="first", created_by=self.admin,
            expires_at=timezone.now() - timedelta(minutes=1),
        )
        self.assertFalse(Block.active().exists())
        response = self.api_post("/api/blocks", {"ip": "127.0.0.2", "reason": "second", "minutes": 5})
        self.assertEqual(response.status_code, 201)
        rows = self.client_csrf.get("/api/blocks").json()["results"]
        self.assertEqual([r["status"] for r in rows], ["active", "expired"])
        expired.refresh_from_db()
        self.assertIsNone(expired.revoked_at)


    def test_mock_cleanup_removes_related_evidence_and_keeps_real_records(self):
        import importlib
        from django.apps import apps
        from django.db import connection
        cleanup = importlib.import_module("soc_demo.migrations.0004_delete_mock_events").delete_mock_events
        simulated = Event.objects.create(method="GET", path="/", detector="mock")
        original = Event.objects.create(method="GET", path="/", detector="real")
        simulated.labels.create(label="demo_signal")
        Review.objects.create(event=simulated, analyst=self.analyst, verdict="benign")
        AuditEntry.objects.create(actor=self.analyst, action="review", target=str(simulated.pk))
        block = Block.objects.create(source_ip="127.0.0.2", reason="manual block", created_by=self.admin,
                                     related_event=simulated, expires_at=timezone.now() + timedelta(minutes=5))
        editor = connection.schema_editor(atomic=False)
        cleanup(apps, editor)
        cleanup(apps, editor)
        self.assertFalse(Event.objects.filter(detector="mock").exists())
        self.assertTrue(Event.objects.filter(pk=original.pk).exists())
        self.assertFalse(Review.objects.filter(event_id=simulated.pk).exists())
        self.assertFalse(AuditEntry.objects.filter(action="review", target=str(simulated.pk)).exists())
        block.refresh_from_db()
        self.assertIsNone(block.related_event_id)
        self.assertTrue(Block.active().filter(pk=block.pk).exists())

    def test_gateway_startup_requires_successful_model_inference(self):
        self.inspectors.model.timeout = 5
        self.inspectors.model.inspect.return_value = {"status": "unknown", "error": "initialization_failed"}
        with self.assertRaisesRegex(RuntimeError, "SecBERT startup failed"):
            verify_model()
        self.inspectors.model.close.assert_called_once()
        self.inspectors.model.inspect.return_value = {"status": "complete"}
        verify_model()
        self.assertEqual(self.inspectors.model.timeout, 5)
