# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The certificate a policy server of your own serves HTTPS with - serve(tls=True), `sequence serve --tls` - and its
SHA-256 fingerprint, which a robot pins: connect("https://...", fingerprint=...) accepts that one certificate and no
other.

    from sequence_ai.engine import tls

    certfile, keyfile = tls.files(True)          # this user's own: made the first time, then kept
    print(tls.fingerprint(certfile))             # what a robot passes as fingerprint=

In one sentence: tls=True → the file kept in this user's configuration folder (folder(): %APPDATA%\\sequence-ai\\tls on
Windows, else $XDG_CONFIG_HOME/sequence-ai/tls or ~/.config/sequence-ai/tls), or, the first time, a self-signed RSA-2048
certificate made there with its key in the same file - by the cryptography package where it is installed, else by the
openssl command → its fingerprint: the SHA-256 of the certificate's DER bytes, as the robot computes it from each
handshake.

WHY a pinned fingerprint, not a CA: a GPU of your own is reached at an address no CA vouches for, and a robot that pins
the certificate its server printed refuses any other - a machine on the way that answers with its own is refused at the
handshake, before the token or an observation is sent.
WHY made once and kept: robots keep the fingerprint they were given, so a server started again serves the same
certificate. Delete the file for a new one: each robot then needs the new fingerprint, and refuses the server until it
has it.
WHY in the configuration folder, not a cache: clearing a cache would change the fingerprint every robot pins.
WHY the key and the certificate in one file, written beside it and linked into place: two servers that start at once
keep one whole pair, never one's key beside the other's certificate.
WHY ten years: a robot checks the pin alone, never the certificate's dates or names, so a certificate that expired would
only fail other clients a user points at the server.
"""
from __future__ import annotations

import datetime
import hashlib
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

__all__ = ["files", "fingerprint", "folder", "kept", "FILE"]

FILE = "serve.pem"            # the key and its certificate, in folder()
DAYS = 3650                   # how long a certificate made here is valid
NAME = "sequence-ai"          # its subject's common name: a robot checks no name, only the pin
_CERTIFICATE = re.compile(r"-----BEGIN CERTIFICATE-----.+?-----END CERTIFICATE-----", re.S)


def folder() -> Path:
    """Where this user's certificate is kept: %APPDATA%\\sequence-ai\\tls on Windows, else
    $XDG_CONFIG_HOME/sequence-ai/tls, else ~/.config/sequence-ai/tls."""
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "sequence-ai" / "tls"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "sequence-ai" / "tls"


def files(tls: Any) -> tuple[str, Optional[str]]:
    """What serve(tls=...) serves HTTPS with, as (certfile, keyfile), keyfile None where certfile holds the key too:
    True, this user's own (kept()); (certfile, keyfile), a certificate of your own. Each is loaded here once, so one
    that does not hold a certificate and its key is said before the server starts (ValueError), not as it does."""
    if tls is True:
        pair: tuple[str, Optional[str]] = (str(kept()), None)
    elif isinstance(tls, (tuple, list)) and len(tls) == 2 and isinstance(tls[0], (str, os.PathLike)) \
            and (tls[1] is None or isinstance(tls[1], (str, os.PathLike))):
        pair = (os.fspath(tls[0]), None if tls[1] is None else os.fspath(tls[1]))
    else:
        raise ValueError(f"tls= is True - a certificate made for this user and kept - or (certfile, keyfile), not "
                         f"{tls!r}")
    try:
        ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(*pair)
    except (OSError, ssl.SSLError) as e:
        # the kept one damaged: a new one is made once it is gone, which each robot then pins anew
        again = ": delete it, and the next start makes another, whose fingerprint each robot then needs" \
            if tls is True else ""
        raise ValueError(f"{pair[0]} does not hold a certificate and its key ({e}){again}") from None
    return pair


def kept(where: Optional[Path] = None) -> Path:
    """This user's certificate with its key, in one file (FILE in folder(), or in `where`): the one kept there, or one
    made there now, the first time. ImportError where neither the cryptography package nor the openssl command is here
    to make one."""
    where = folder() if where is None else Path(where)
    path = where / FILE
    if path.exists():
        return path
    where.mkdir(mode=0o700, parents=True, exist_ok=True)
    pem = _made()
    # written beside it, readable by this user alone (mkstemp makes it 0600), then linked into place: whole at once or
    # not at all, and never over the one another start made meanwhile
    fd, part = tempfile.mkstemp(dir=where, prefix=".serve-", suffix=".pem")
    try:
        with os.fdopen(fd, "w") as out:
            out.write(pem)
        try:
            os.link(part, path)
        except FileExistsError:
            pass                                    # another start made one first: its pair is the one kept
    finally:
        os.unlink(part)
    return path


def fingerprint(certfile: str | os.PathLike) -> str:
    """The SHA-256 of the first certificate in `certfile` (PEM), over its DER bytes, as 64 hex digits: what a robot
    passes as connect(fingerprint=...) and compares each handshake's certificate with."""
    found = _CERTIFICATE.search(Path(certfile).read_text())
    if found is None:
        raise ValueError(f"{certfile} holds no PEM certificate")
    return hashlib.sha256(ssl.PEM_cert_to_DER_cert(found.group(0))).hexdigest()


def _made() -> str:
    """A new key and its self-signed certificate, PEM, the key first: by the cryptography package where it is
    installed, else by the openssl command (most Linux and macOS machines have it); ImportError with neither."""
    made = _by_cryptography()
    if made is None:
        made = _by_openssl()
    if made is None:
        raise ImportError("serve(tls=True) makes its certificate with the cryptography package or the openssl "
                          "command, and this machine has neither: pip install cryptography - or pass "
                          "tls=(certfile, keyfile), a certificate of your own")
    return made


def _by_cryptography() -> Optional[str]:
    """The pair made in this process by the cryptography package; None where it is not installed."""
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError:
        return None
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, NAME)])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                   .serial_number(x509.random_serial_number())
                   .not_valid_before(now - datetime.timedelta(days=1))      # a clock a little behind still takes it
                   .not_valid_after(now + datetime.timedelta(days=DAYS))
                   .sign(key, hashes.SHA256()))
    return (key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                              serialization.NoEncryption()).decode()
            + certificate.public_bytes(serialization.Encoding.PEM).decode())


def _by_openssl() -> Optional[str]:
    """The pair made by the openssl command (OpenSSL or LibreSSL: RSA and these options are in both); None where there
    is no openssl here. RuntimeError, with its words, where it fails."""
    openssl = shutil.which("openssl")
    if openssl is None:
        return None
    # its two files in a folder of this process's own (0700): the key is never another user's to read, not even here
    with tempfile.TemporaryDirectory() as scratch:
        key, certificate = os.path.join(scratch, "key.pem"), os.path.join(scratch, "certificate.pem")
        made = subprocess.run([openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key,
                               "-out", certificate, "-days", str(DAYS), "-subj", f"/CN={NAME}"],
                              capture_output=True, text=True, timeout=120)
        if made.returncode != 0:
            raise RuntimeError(f"openssl could not make a certificate: {made.stderr.strip()[-500:]}")
        return Path(key).read_text() + Path(certificate).read_text()
