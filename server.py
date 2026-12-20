import json
import os
import re
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).parent
STATIC_DIR = ROOT / "static"
OUTPUT_FILE = ROOT / "ui_output.json"

MAX_DOMAINS = 5
MAX_LOG_LINES = 300
HOST = "127.0.0.1"
PORT = 5000

load_dotenv(ROOT / ".env")

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

# Labels like 'example', joined by dots, ending in a 2+ letter TLD
DOMAIN_RE = re.compile(r"^(?:[a-z0-9][a-z0-9-]*\.)+[a-z]{2,}$")

# Only one run at a time; the frontend polls this shared state
job = {"status": "idle", "log": [], "domains": []}
job_lock = threading.Lock()


def clean_domain(raw: str) -> str | None:
    """Normalize user input to a bare domain, or return None if it looks invalid."""
    value = raw.strip().lower()
    value = re.sub(r"^https?://", "", value)
    value = value.split("/")[0]
    if value.startswith("www."):
        value = value[4:]
    return value if DOMAIN_RE.match(value) else None


def run_job(domains: list[str]) -> None:
    """Run main.py in a subprocess and collect its output lines."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    if OUTPUT_FILE.exists():
        OUTPUT_FILE.unlink()  # avoid showing stale results

    ok = False
    try:
        process = subprocess.Popen(
            [sys.executable, "main.py", "--domains", *domains, "--output", str(OUTPUT_FILE)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            with job_lock:
                job["log"].append(line.rstrip())
                del job["log"][:-MAX_LOG_LINES]
        process.wait()
        ok = process.returncode == 0 and OUTPUT_FILE.exists()
    except Exception as exc:  # keep the server alive whatever happens
        with job_lock:
            job["log"].append(f"Server error: {exc}")

    with job_lock:
        job["status"] = "done" if ok else "failed"


@app.get("/")
def index():
    """Serve the single-page frontend."""
    return send_from_directory(STATIC_DIR, "index.html")


@app.post("/api/run")
def api_run():
    """Validate the domains and start a background run."""
    body = request.get_json(silent=True) or {}
    raw = body.get("domains", [])
    if not isinstance(raw, list):
        return jsonify(error="Invalid request."), 400

    domains: list[str] = []
    for item in raw:
        if isinstance(item, str):
            domain = clean_domain(item)
            if domain and domain not in domains:
                domains.append(domain)

    if not domains:
        return jsonify(error="Enter at least one valid domain, e.g. stripe.com"), 400
    if len(domains) > MAX_DOMAINS:
        return jsonify(error=f"Please use at most {MAX_DOMAINS} domains per case."), 400
    if not os.getenv("GEMINI_API_KEY"):
        return jsonify(error="GEMINI_API_KEY is missing in your .env file."), 400

    with job_lock:
        if job["status"] == "running":
            return jsonify(error="A case is already running. Please wait."), 409
        job.update(status="running", log=[], domains=domains)

    threading.Thread(target=run_job, args=(domains,), daemon=True).start()
    return jsonify(ok=True, domains=domains)


@app.get("/api/status")
def api_status():
    """Return the current run state and log lines."""
    with job_lock:
        return jsonify(
            status=job["status"], log=list(job["log"]), domains=list(job["domains"])
        )


@app.get("/api/results")
def api_results():
    """Return the results of the latest run, if any."""
    if not OUTPUT_FILE.exists():
        return jsonify(error="No results yet."), 404
    try:
        return jsonify(json.loads(OUTPUT_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return jsonify(error="Results file could not be read."), 500


if __name__ == "__main__":
    url = f"http://{HOST}:{PORT}"
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=HOST, port=PORT, debug=False, threaded=True)