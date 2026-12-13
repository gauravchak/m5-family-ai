#!/usr/bin/env python3
"""Verify the repository contains zero real secrets, keys, LAN IPs, or personal user home paths.

Optionally pass comma-separated extra literal terms via `SECRET_AUDIT_EXTRA_TERMS`
without checking personal identifiers into git.
"""

from __future__ import annotations

import os
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "runs", "flywheel"}

_ALLOWED_LOCAL_HOSTS = {"com.local", "home-mac.local", "demo-mac.local", "test-mac.local"}

PATTERNS = [
    ("real_omlx_key", re.compile(r"omlx-[0-9a-f]{16,}")),
    ("real_hf_token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("real_sk_key", re.compile(r"sk-[A-Za-z0-9_-]{20,}")),
    ("hardcoded_user_home", re.compile(r"/Users/(?!<YOUR_USER>|<USER>|Shared\b|shared\b)[A-Za-z0-9._-]+")),
    ("literal_rfc1918_ip", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")),
    ("hardcoded_mdns_host", re.compile(r"\b[A-Za-z0-9-]+\.local\b")),
]


def scan_repo(root: pathlib.Path = ROOT) -> list[str]:
    extra_raw = os.environ.get("SECRET_AUDIT_EXTRA_TERMS", "")
    extra_patterns = [
        (f"extra_term:{t.strip()}", re.compile(re.escape(t.strip()), re.IGNORECASE))
        for t in extra_raw.split(",")
        if t.strip()
    ]
    all_patterns = [*PATTERNS, *extra_patterns]

    findings: list[str] = []
    for path in sorted(root.rglob("*")):
        if path.is_dir() or any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.name in ("secret_audit.py", "test_secret_audit.py"):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(root)
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, rx in all_patterns:
                m = rx.search(line)
                if m:
                    if label == "hardcoded_mdns_host" and m.group(0).lower() in _ALLOWED_LOCAL_HOSTS:
                        continue
                    findings.append(f"{rel}:{lineno}: [{label}] {line.strip()[:120]}")
    return findings


def main() -> int:
    hits = scan_repo()
    if hits:
        print("SECRET_AUDIT_FAIL:")
        for h in hits:
            print(" ", h)
        return 1
    print("SECRET_AUDIT_OK: zero secrets or personal identifiers found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
