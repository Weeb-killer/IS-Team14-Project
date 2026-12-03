# Team 14 SecBERT SOC Demo

The SecBERT gateway captures HTTP requests, runs detection, and forwards allowed requests to a local website or API. Use the Dashboard to inspect request content, SecBERT results, gateway decisions, and HTTP status codes. The launcher can start a built-in test website or connect to an existing local backend.

```mermaid
flowchart LR
    Client["Browser or API client"] --> Gateway["Gateway · 18080"]
    Gateway -->|Allowed requests| Backend["Local website or API"]
    Gateway -->|Request and detection records| Log["Request log"]
    Log --> Dashboard["Dashboard · 18081"]
```

## 1. Set up Linux

Install Git and Python 3.11 or newer with `venv` support. On Debian or Ubuntu, if your system Python meets the version requirement, you can install the tools with `sudo apt install git python3-venv unzip`. Check `python3 --version` before creating the environment.

The gateway imports shared inference code from `src/http_attack_agent/`, maintained on `main`. For a fresh `app` checkout, the commands below copy that package from `origin/main` into the local working tree. If your checkout already contains both directories, start in `IS-Team14-Project-APP/` with the virtual environment setup.

```bash
git clone --branch app https://github.com/Weeb-killer/IS-Team14-Project.git
git -C IS-Team14-Project restore --source=origin/main --worktree -- src/http_attack_agent
cd IS-Team14-Project/IS-Team14-Project-APP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-model.txt
```

If you installed a newer Python alongside an older system version, use its executable, such as `python3.11`, to create `.venv`. When you open a new terminal, return to `IS-Team14-Project-APP/` and reactivate the environment with `source .venv/bin/activate`. The same virtual environment commands work on macOS. Windows users can follow [Windows setup](#windows-setup).

## 2. Prepare the SecBERT checkpoint

### Model weights download

| Archive | Purpose | Download |
| --- | --- | --- |
| `secbert-frozen.zip` | Trained SecBERT checkpoint. Required to start the demo. | [Google Drive](https://drive.google.com/file/d/1fLKMIr7g10elq0ODzX6Czw9OHj48fgFf/view?usp=drive_link) |
| `secbert-concept.zip` | Optional files for [concept probe evidence](#concept-probes). | [Google Drive](https://drive.google.com/file/d/1RPF_cLTZ-FXRVC8Kq_3wlR1E5uOTQJBA/view?usp=drive_link) |

### Extract the checkpoint

Extract `secbert-frozen.zip` into `IS-Team14-Project-APP/artifacts/secbert-frozen/`. On Linux, if your browser saved the ZIP in `~/Downloads`, run the following from the app directory.

```bash
mkdir -p artifacts/secbert-frozen
unzip "$HOME/Downloads/secbert-frozen.zip" -d artifacts/secbert-frozen
```

The extracted `model.pt` and `metadata.json` should be directly inside `artifacts/secbert-frozen/`. Keep the other checkpoint files and subdirectories together.

```text
IS-Team14-Project/
  src/http_attack_agent/
  IS-Team14-Project-APP/
    requirements-model.txt
    soc_demo/
    artifacts/
      secbert-frozen/
        metadata.json
        model.pt
        embedding_head.pt
        backbone_config/
          config.json
        tokenizer/
          tokenizer.json
          tokenizer_config.json
```

The standard demo requires the trained checkpoint and runs on CPU by default. To use a checkpoint directory elsewhere, start with `python -m soc_demo.run_local --checkpoint /path/to/secbert-frozen`.

## 3. Start the demo and sign in

Run the launcher from `IS-Team14-Project-APP/` with the virtual environment active.

```bash
python -m soc_demo.run_local
```

The launcher applies SQLite migrations, creates local accounts, starts the services, and checks that SecBERT loads. Wait for `SecBERT ready.` and the Dashboard address.

| Service | Address | What to use it for |
| --- | --- | --- |
| Dashboard | [http://localhost:18081/](http://localhost:18081/) | Sign in and inspect requests. |
| SecBERT gateway | [http://127.0.0.1:18080/](http://127.0.0.1:18080/) | Open the test website through the gateway and generate captured requests. |
| Built-in website | [http://127.0.0.1:19000/](http://127.0.0.1:19000/) | Check the upstream site directly. Direct requests bypass the gateway. |

Keep the launcher terminal open while using the demo. Press `Ctrl+C` in that terminal to stop the services it started.

### Find your Dashboard username and password

The launcher creates `admin` and `analyst` with randomly generated local passwords. Find the file path on the `Local account credentials:` line in the terminal. By default, it is `soc_demo/.local/credentials.json` inside the app directory. To display the account passwords in a separate terminal, activate the virtual environment there and run the following command from the app directory.

```sh
python -c "import json; from soc_demo.run_local import credentials_path; accounts = json.loads(credentials_path().read_text(encoding='utf-8')); print('admin:', accounts['admin']); print('analyst:', accounts['analyst'])"
```

| Username | Access |
| --- | --- |
| `admin` | Inspect and review requests, change gateway modes, clear the live log, and block or unblock IPs. |
| `analyst` | Inspect and review requests. |

Each new local setup gets its own passwords. Use the same credentials when restarting an existing setup.

### Windows setup

With Git and Python 3.11 or newer installed, follow the Git commands in step 1 to get the app and its shared inference code. From `IS-Team14-Project-APP/`, create the virtual environment and install dependencies in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
```

Extract the model archive into `artifacts/secbert-frozen/` as described in step 2. Start the demo with `.\start-soc-demo.ps1` or `.\.venv\Scripts\python.exe -m soc_demo.run_local`. For the other Python commands in this guide, use `.\.venv\Scripts\python.exe` from the app directory.

## 4. Verify GET and POST requests

1. Sign in to the Dashboard and check **Gateway mode** on **Overview**. A fresh database starts in **Observe**. The selected mode is saved across restarts.
2. Open the [test page through the gateway](http://127.0.0.1:18080/). Select **Send normal GET** to request `/demo/health`. Return to the page and select **Send POST** to submit the sample message to `/demo/message`.
3. In [Dashboard → Requests](http://localhost:18081/#requests), find `GET /demo/health` and `POST /demo/message`. Each should show a forwarded HTTP 200 response, and its SecBERT result should appear after inspection completes. **Request content** contains a redacted preview. **Parsed view** shows parameters and form data, and **HTTP view** shows the reconstructed request. **SecBERT analysis** shows scores and thresholds. **Request information** shows the gateway decision and response status.

**Clear request log** resets the live request list and Overview request statistics. Use **View history** to see earlier requests. Request previews redact recognized credential fields, cap target and body previews at 32 KiB each, and expire after seven days. Use synthetic traffic for the demo and keep the local database private.

## 5. Connect an existing local website or API

Stop the running demo with `Ctrl+C`. In a separate terminal, start your website or API and confirm it responds directly on its local port. If it listens at `http://127.0.0.1:3000`, launch the gateway and Dashboard from the app directory with the following command.

```sh
python -m soc_demo.run_local --upstream http://127.0.0.1:3000
```

`--upstream` takes a local HTTP origin, such as `http://localhost:3000`, with a dedicated backend port. In this mode, the launcher runs the gateway and Dashboard. It skips the built-in website. Use the gateway port `18080` with your site's paths. For example, send `/catalog?page=2` to `http://127.0.0.1:18080/catalog?page=2`. The Dashboard still uses `http://localhost:18081/`.

The request log covers traffic through the gateway. If a page loads but an API request is missing, check the browser's Network tab for an absolute API URL or a redirect directly to the upstream port. Use relative URLs or configure the site's public origin to use the gateway. The demo handles HTTP requests and rejects WebSocket upgrades.

### Run the gateway and Dashboard separately

To manage the processes in separate terminals, run `python -m soc_demo.run_local --init-only` once to prepare the database and accounts. Repeat initialization after pulling database migrations. With the upstream already running, run the gateway and Dashboard commands in separate terminals, each from the app directory with the virtual environment active.

```sh
python -m soc_demo.serve gateway --upstream http://127.0.0.1:3000
```

```sh
python -m soc_demo.serve dashboard
```

## 6. Observe and Enforce

| Mode | Gateway behavior |
| --- | --- |
| **Observe** | Forwards valid requests from unblocked IPs and records detection results. |
| **Enforce** | Returns HTTP 403 when SecBERT flags a request as an attack and automatically blocks the source IP for 10 minutes. |

An automatic block appears in **IP Management** as **SecBERT (automatic)**. An admin can revoke it with **Unblock**. The next request is inspected under the current mode and can create a new block if SecBERT flags it again. Existing IP blocks apply in both modes. The Dashboard remains reachable on port 18081 when the gateway blocks the local demo IP.

To check manual block and recovery, create a short block for the local client IP in **IP Management**, confirm HTTP 403 through the gateway, select **Unblock**, and retry an ordinary GET in **Observe**.

As an admin, open **Thresholds** in the Dashboard sidebar. Select a class's percentage, adjust it in five-percentage-point steps, and select **Save** or press Enter. The gateway uses the saved setting for subsequent requests in both modes. The overrides are stored locally in `soc_demo/.local/secbert-thresholds.json` under the app directory, or under `SOC_DEMO_STATE` if configured.

SQL Injection defaults to **95%**, which can be set at startup with `SOC_SQL_INJECTION_THRESHOLD` as a decimal probability. Other classes default to their checkpoint thresholds. A saved per-class setting takes precedence over that class's default. Optional CRS results appear as separate evidence.

## 7. Tests and troubleshooting

From `IS-Team14-Project-APP/`, run the Django test suite using the same virtual environment.

```sh
python -B manage.py test soc_demo --settings=soc_demo.settings
```

The suite uses controlled detector results to check the request and IP management workflows, including Enforce, automatic blocking, and unblocking. Use the [startup](#3-start-the-demo-and-sign-in) and [request verification](#4-verify-get-and-post-requests) steps to check the real checkpoint on the presentation machine.

| Symptom | Check |
| --- | --- |
| `venv` is unavailable | Install the `venv` package for the Python version you are using, then recreate `.venv/`. |
| `No module named http_attack_agent` | Check for `src/http_attack_agent/data.py` at the repository root. Step 1 shows how to obtain the package from `main` for a fresh `app` checkout. |
| `SecBERT is missing ...` | Check the extraction path for an extra `secbert-frozen/` directory. |
| Port already in use | Stop the previous demo from its terminal, then restart. |
| `Cannot connect to upstream` or `Upstream unavailable` | Start or restart the configured local website and verify its URL directly. |
| HTTP 403 after unblocking | Check the new request entry for **Blocked by IP list** or **Blocked by SecBERT**. The two labels indicate which check denied that request. |

Keep `.venv/`, `artifacts/`, `soc_demo/.local/`, credentials, SQLite files, and evidence caches local.

## 8. Optional detection evidence

### Concept probes

Download `secbert-concept.zip` from [Model weights download](#model-weights-download) and place the checkpoint-matched bank files at `artifacts/secbert-concepts/bank/concept_bank.npz` and `artifacts/secbert-concepts/bank/probe_report.json`. Set both paths in the gateway terminal before starting it.

Windows PowerShell:

```powershell
$env:SECBERT_CHECKPOINT = (Resolve-Path .\artifacts\secbert-frozen).Path
$env:SECBERT_PROBE_BANK = (Resolve-Path .\artifacts\secbert-concepts\bank).Path
```

macOS or Linux:

```bash
export SECBERT_CHECKPOINT="$PWD/artifacts/secbert-frozen"
export SECBERT_PROBE_BANK="$PWD/artifacts/secbert-concepts/bank"
```

### Live OWASP Core Rule Set evidence

The CRS adapter needs libModSecurity 3 and the rule files. For the original Ubuntu 24.04 or WSL setup, install the `libmodsecurity3t64` package and use a Linux Python virtual environment. Run the commands below from the APP directory in the gateway terminal to use the rules version from the original demo.

```bash
git clone --depth 1 --branch v4.10.0 https://github.com/coreruleset/coreruleset.git artifacts/crs-4.10.0
export OWASP_CRS="$PWD/artifacts/crs-4.10.0"
export CRS_PARANOIA=1
```

Keep `crs-setup.conf.example`, the request rules, and their data files together. If the rules are already present, set the environment variables using their location. Start the demo from the same terminal and open **CRS evidence** in a request detail. SecBERT drives Enforce decisions. The Dashboard displays CRS results as separate evidence.
