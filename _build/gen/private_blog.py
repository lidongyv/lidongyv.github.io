# -*- coding: utf-8 -*-
"""Password-gated disclosure of blog entries.

The site is static.  Entries flagged ``private`` are left out of the public
blog listing and sitemap; their HTML is AES-GCM encrypted in the listing page
and can only be inserted after the visitor enters the local password.

This is deliberately only a light "hide the listing entry" gate: the private
entry's own URL stays public (by design), and a short password on a static site
is not a security boundary.
"""

import base64
import hashlib
import io
import json
import os

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.dirname(HERE)
CONFIG = os.path.join(BUILD, "sources.local.json")

# Fixed, non-secret KDF salt/domain.  IV is derived from the plaintext so a
# given page is byte-for-byte reproducible across builds.
_SALT = b"lidongyv-private-blog-v1"
_IV_DOMAIN = b"lidongyv-private-blog-iv-v1\0"
_ITERATIONS = 200_000


def _password():
    try:
        with io.open(CONFIG, encoding="utf-8") as fh:
            cfg = json.load(fh)
    except Exception:
        cfg = {}
    password = cfg.get("private_blog_password") or ""
    if not password:
        raise RuntimeError(
            "private_blog_password is missing from _build/sources.local.json; "
            "refusing to render private blog entries without a local password."
        )
    return password


def _b64(data):
    return base64.b64encode(data).decode("ascii")


def encrypt_text(plaintext):
    """Encrypt *plaintext* for the browser gate; returns a JSON-safe dict."""
    data = plaintext.encode("utf-8")
    salt = _SALT
    iv = hashlib.sha256(_IV_DOMAIN + data).digest()[:12]
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=_ITERATIONS,
    )
    key = kdf.derive(_password().encode("utf-8"))
    ciphertext = AESGCM(key).encrypt(iv, data, None)
    return {
        "v": 1,
        "iter": _ITERATIONS,
        "salt": _b64(salt),
        "iv": _b64(iv),
        "ct": _b64(ciphertext),
    }
