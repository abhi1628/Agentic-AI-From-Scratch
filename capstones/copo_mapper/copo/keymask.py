"""Masking for the shared AI key, so it is not stored in plain text in the repository or the web app.

This only stops casual copying (a glance at the repository, GitHub's secret scanner, a search engine).
The web app has to unmask the key to use it, so anyone who opens the browser's developer tools can still
read it. Use a free-tier key with no billing attached, and replace it if it is misused.

Make a masked key with ``python -m copo mask-key`` or the "mask.html" page of the web app; both give the
same text, which starts with "copo1:".
"""

from __future__ import annotations

import base64

PREFIX = "copo1:"
_PAD = b"CO-PO Mapper: question papers for NBA. Prof. Abhishek Singh, BGIEM."


def _xor(data: bytes) -> bytes:
    return bytes(b ^ _PAD[i % len(_PAD)] ^ (i * 7 & 0xFF) for i, b in enumerate(data))


def mask(key: str) -> str:
    key = key.strip()
    if not key:
        return ""
    return PREFIX + base64.urlsafe_b64encode(_xor(key.encode())[::-1]).decode().rstrip("=")


def unmask(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    if not text.startswith(PREFIX):
        return text  # a plain key (a teacher's own)
    body = text[len(PREFIX):]
    body += "=" * (-len(body) % 4)
    return _xor(base64.urlsafe_b64decode(body)[::-1]).decode()
