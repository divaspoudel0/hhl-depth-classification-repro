from __future__ import annotations

import base64
import json
import os

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_CONFIG = Path.home() / ".config" / "hhlrepro" / "molab.json"
POLL_INTERVAL = 5.0


def load_endpoint() -> tuple[str, str, str]:
    url = os.environ.get("MOLAB_URL")
    token = os.environ.get("MOLAB_TOKEN")
    session = os.environ.get("MOLAB_SESSION")
    if url and token and session:
        return url.rstrip("/"), token, session
    if not DEFAULT_CONFIG.exists():
        raise SystemExit(f"missing molab credentials at {DEFAULT_CONFIG}")
    payload = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    return (
        str(payload["url"]).rstrip("/"),
        str(payload["token"]),
        str(payload["session"]),
    )


def snapshot(root: Path) -> tuple[bytes, str]:
    import hashlib
    import io
    import tarfile

    buffer = io.BytesIO()
    skip = {".git", "__pycache__", "results", "runs", ".venv"}
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root)
            if any(part in skip for part in relative.parts):
                continue
            if path.is_file():
                archive.add(path, arcname=str(relative).replace("\\", "/"))
    payload = buffer.getvalue()
    return payload, hashlib.sha256(payload).hexdigest()[:12]


def execute(url: str, token: str, session: str, code: str) -> str:
    request = urllib.request.Request(
        url + "/api/kernel/execute",
        data=json.dumps({"code": code}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Marimo-Client": "marimo-pair-execute",
            "Marimo-Stable-Session-Id": session,
            "Authorization": f"Bearer {token}",
            "User-Agent": "hhlrepro-relay/1.0",
        },
        method="POST",
    )
    chunks: list[str] = []
    current: str | None = None
    with urllib.request.urlopen(request, timeout=600) as response:
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("event: "):
                current = line[len("event: "):]
            elif line.startswith("data: ") and current in {"stdout", "stderr"}:
                chunks.append(json.loads(line[len("data: "):])["data"])
    return "".join(chunks)


def bootstrap_payload(name: str, archive: bytes) -> str:
    encoded = base64.b64encode(archive).decode("ascii")
    return f"""
import base64, os, subprocess
root = "/marimo/work/runs/{name}"
os.makedirs(root, exist_ok=True)
open(root + "/src.tar", "wb").write(base64.b64decode({encoded!r}))
subprocess.run(["tar", "-xf", root + "/src.tar", "-C", root], check=True)
os.remove(root + "/src.tar")
log = root + "/run.log"
open(log, "w").close()
command = "cd " + root + " && /marimo/work/venv/bin/python -m hhlrepro; echo EXIT:$? >> " + log
subprocess.Popen(["bash", "-lc", command], stdout=open(log, "a"),
                 stderr=subprocess.STDOUT, start_new_session=True)
print("submitted")
"""


def poll_code(name: str, offset: int) -> str:
    return f"""
root = "/marimo/work/runs/{name}"
with open(root + "/run.log", "r", errors="replace") as handle:
    handle.seek({offset})
    chunk = handle.read()
print(repr(chunk))
"""


def main() -> int:
    url, token, session = load_endpoint()
    root = Path.cwd()
    archive, commit = snapshot(root)
    name = f"{commit}-{int(time.time())}"
    print(f"submitting snapshot {commit} ({len(archive)} bytes) to molab", flush=True)
    execute(url, token, session, bootstrap_payload(name, archive))
    offset = 0
    started = time.time()
    while True:
        time.sleep(POLL_INTERVAL)
        chunk = execute(url, token, session, poll_code(name, offset))
        if chunk:
            try:
                text = eval(chunk.strip(), {"__builtins__": {}}, {})
            except Exception:
                text = chunk
            if text:
                sys.stdout.write(text)
                sys.stdout.flush()
                offset += len(text.encode("utf-8"))
        if "EXIT:" in chunk:
            break
        if time.time() - started > 12 * 3600:
            print("relay timeout", file=sys.stderr)
            return 2
    final = execute(url, token, session, poll_code(name, 0))
    try:
        full_log = eval(final.strip(), {"__builtins__": {}}, {})
    except Exception:
        full_log = final
    for line in reversed(full_log.splitlines()):
        if line.startswith("EXIT:"):
            return int(line.split(":", 1)[1].strip() or 1)
    return 1


if __name__ == "__main__":
    sys.exit(main())
