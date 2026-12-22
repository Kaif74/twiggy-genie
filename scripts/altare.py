"""Start the prebuilt Twiggy distribution on Altare's official Python image."""

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    if not (root / "dist/index.html").is_file():
        raise SystemExit("Missing frontend. Use the deploy/altare distribution.")
    host = urlsplit(os.environ.get("ALTARE_URL", "")).hostname
    if host:
        os.environ["PUBLIC_HOSTS"] = ",".join(
            filter(None, [host, os.getenv("PUBLIC_HOSTS")])
        )
    os.environ["SECURE_COOKIE"] = "1"
    requirements = root / "requirements.txt"
    key = hashlib.sha256(requirements.read_bytes()).hexdigest()[:16]
    cache = Path("/data")
    cache.mkdir(exist_ok=True)
    env = cache / f"python-{sys.version_info.minor}-{key}"
    python = str(env / "bin/python")
    marker = env / ".ready"
    if not marker.exists():
        print("Installing pinned runtime dependencies", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
        subprocess.run(
            [
                python,
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "-q",
                "-r",
                str(requirements),
            ],
            check=True,
        )
        marker.touch()
    archive = cache / "twiggy-v1.zip"
    if not archive.exists():
        import urllib.request

        from dataset import SHA, URL

        with urllib.request.urlopen(URL, timeout=45) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise SystemExit("Invalid dataset checksum")
        archive.write_bytes(raw)
    subprocess.run([python, "scripts/dataset.py", str(archive)], check=True)
    if not os.environ.get("DATABASE_URL"):
        print("Waiting for Altare Postgres attachment and restart", flush=True)
        time.sleep(300)
        raise SystemExit("Connect the database to this application")
    if not os.environ["DATABASE_URL"].startswith(
        ("postgresql://", "postgresql+psycopg://", "postgres://")
    ):
        raise SystemExit("This deployment requires PostgreSQL")
    subprocess.run([python, "-m", "alembic", "upgrade", "head"], check=True)
    os.execl(
        python,
        python,
        "-m",
        "uvicorn",
        "genie.app:app",
        "--host",
        "0.0.0.0",
        "--port",
        os.getenv("PORT", "8000"),
        "--no-access-log",
    )


if __name__ == "__main__":
    main()
