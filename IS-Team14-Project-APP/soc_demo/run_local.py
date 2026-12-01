"""Initialize the isolated demo database and start the local services."""
import argparse
import errno
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
PORTS = {"website": 19000, "gateway": 18080, "dashboard": 18081}
DEMO_UPSTREAM = "http://127.0.0.1:19000"


def credentials_path():
    state = Path(os.environ.get("SOC_DEMO_STATE", APP / "soc_demo" / ".local"))
    return state / "credentials.json"


def local_upstream(value):
    address = re.fullmatch(r"http://(?:127\.0\.0\.1|localhost):([0-9]{1,5})/?", value)
    if address:
        port = int(address[1])
        if 1 <= port <= 65535 and port not in (PORTS["gateway"], PORTS["dashboard"]):
            return f"http://127.0.0.1:{port}"
    raise argparse.ArgumentTypeError(
        "Use a local HTTP origin, such as http://127.0.0.1:3000, with a separate upstream port."
    )


def assert_available(ports):
    for name, port in ports.items():
        with socket.socket() as sock:
            result = sock.connect_ex(("127.0.0.1", port))
            if result in {errno.EACCES, 10013}:
                raise SystemExit(
                    "This execution environment blocks loopback connections. "
                    "Run the demo from your regular terminal."
                )
            if result == 0:
                raise SystemExit(f"{name} port {port} is already in use.")


def require_upstream(upstream):
    # local_upstream has already normalized the origin to an IPv4 loopback address.
    port = int(upstream.rsplit(":", 1)[1])
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            pass
    except OSError:
        raise SystemExit(
            f"Cannot connect to upstream {upstream}. Start that website first, "
            "verify it opens directly, then start the gateway again."
        ) from None


def initialize(upstream=DEMO_UPSTREAM, *, checkpoint_dir=None):
    requirements = "requirements-model.txt"
    modules = ("django", "waitress", "httpcore", "yaml", "numpy", "pandas",
               "torch", "transformers", "safetensors")
    missing = [name for name in modules if find_spec(name) is None]
    if missing:
        raise SystemExit(
            f"Missing dependencies: {', '.join(missing)}. "
            f"Install them in this environment with python -m pip install -r {requirements}."
        )
    os.environ.update(
        DJANGO_SETTINGS_MODULE="soc_demo.settings",
        TRAINING_REPO=str(APP.parent),
        GATEWAY_UPSTREAM=upstream,
    )
    checkpoint = Path(
        checkpoint_dir or os.environ.get("SECBERT_CHECKPOINT") or APP / "artifacts" / "secbert-frozen"
    )
    if not checkpoint.is_absolute():
        checkpoint = APP / checkpoint
    for name in ("model.pt", "metadata.json", "backbone_config/config.json", "tokenizer"):
        if not (checkpoint / name).exists():
            raise SystemExit(
                f"SecBERT is missing {checkpoint / name}. "
                "Use --checkpoint to select the checkpoint directory."
            )
    os.environ["SECBERT_CHECKPOINT"] = str(checkpoint)

    credential_path = credentials_path()
    credential_path.parent.mkdir(parents=True, exist_ok=True)
    if credential_path.exists():
        setup = json.loads(credential_path.read_text(encoding="utf-8"))
    else:
        setup = {
            "secret": secrets.token_urlsafe(48),
            "admin": secrets.token_urlsafe(15),
            "analyst": secrets.token_urlsafe(15),
        }
        credential_path.write_text(json.dumps(setup, indent=2), encoding="utf-8")
    os.environ["DJANGO_SECRET_KEY"] = setup["secret"]

    import django
    django.setup()
    from django.contrib.auth.models import Group, User
    from django.core.management import call_command

    call_command("migrate", interactive=False, verbosity=0)
    analysts, _ = Group.objects.get_or_create(name="SOC Analysts")
    for name in ("admin", "analyst"):
        user, created = User.objects.get_or_create(username=name, defaults={"is_staff": name == "admin"})
        if created:
            user.set_password(setup[name])
            user.save(update_fields=["password"])
        if name == "analyst":
            user.groups.add(analysts)
    return credential_path


def wait_for_port(process, port, timeout=12):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"Local service for port {port} exited early.")
        with socket.socket() as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise SystemExit(f"Local service did not become ready on port {port}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--detector", choices=("real",), help=argparse.SUPPRESS,
    )
    parser.add_argument("--checkpoint", type=Path, help="Directory containing the local SecBERT checkpoint.")
    parser.add_argument("--upstream", type=local_upstream, help="HTTP origin of an existing local website.")
    parser.add_argument("--init-only", action="store_true", help="Create the database and local accounts, then exit.")
    options = parser.parse_args()
    if options.init_only:
        credential_path = initialize(checkpoint_dir=options.checkpoint)
        print(f"Local account credentials: {credential_path}", flush=True)
        return
    ports = PORTS.copy()
    if options.upstream:
        require_upstream(options.upstream)
        ports.pop("website")
    upstream = options.upstream or DEMO_UPSTREAM
    assert_available(ports)
    credential_path = initialize(upstream, checkpoint_dir=options.checkpoint)
    from django.conf import settings
    services = []
    try:
        for name, port in ports.items():
            service = subprocess.Popen([sys.executable, "-B", "-m", "soc_demo.serve", name], cwd=APP)
            services.append(service)
            timeout = settings.MODEL_STARTUP_TIMEOUT + max(settings.MODEL_TIMEOUT, 30) + 15 if name == "gateway" else 12
            wait_for_port(service, port, timeout=timeout)
        print("Dashboard: http://localhost:18081", flush=True)
        print("Protected website through gateway: http://127.0.0.1:18080", flush=True)
        print(f"Upstream: {upstream}", flush=True)
        print(f"Local account credentials: {credential_path}", flush=True)
        while all(service.poll() is None for service in services):
            time.sleep(0.5)
        raise SystemExit("A local service exited. Check the console for errors.")
    except KeyboardInterrupt:
        pass
    finally:
        for service in services:
            if service.poll() is None:
                service.terminate()
        for service in services:
            service.wait()


if __name__ == "__main__":
    main()
