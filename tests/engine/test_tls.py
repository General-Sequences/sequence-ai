# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The certificate a policy server of your own serves HTTPS with (engine/tls.py), and serve(tls=...) on it: made once for
this user and kept - the same fingerprint at every start, its key readable by this user alone, one whole pair kept when
two starts make one at once - by the cryptography package or, without it, the openssl command; a certificate of your
own taken as it is, and one that holds no key refused before anything starts; the fingerprint the SHA-256 a TLS client
computes from the handshake; and serve() printing it, its address https://, a robot that pins another certificate
refused.

    python -m pytest -q tests/engine/test_tls.py
"""
from __future__ import annotations

import os
import shutil
import socket
import ssl
import stat
import threading
import time

import pytest

from sequence_ai.engine import tls

httpx = pytest.importorskip("httpx")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """This user's configuration folder, a new one for each test: where tls=True keeps its certificate."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("APPDATA", raising=False)
    return tmp_path / "config" / "sequence-ai" / "tls"


@pytest.fixture(params=["cryptography", "openssl"])
def maker(request, monkeypatch):
    """Each way a certificate is made: the cryptography package where it is installed, else the openssl command."""
    if request.param == "cryptography":
        pytest.importorskip("cryptography")
        monkeypatch.setattr(tls, "_by_openssl", lambda: pytest.fail("openssl used where cryptography is installed"))
    else:
        if shutil.which("openssl") is None:
            pytest.skip("no openssl command here")
        monkeypatch.setattr(tls, "_by_cryptography", lambda: None)          # a machine without the package
    return request.param


def _presented(certfile: str, keyfile=None) -> bytes:
    """The DER bytes of the certificate a TLS server on `certfile` presents in a handshake on this machine."""
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(certfile, keyfile)
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.check_hostname, client.verify_mode = False, ssl.CERT_NONE
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)

        def accept():
            conn, _ = listener.accept()
            try:
                with server.wrap_socket(conn, server_side=True) as secured:
                    secured.recv(1)                                          # until the client is gone
            except OSError:
                pass

        thread = threading.Thread(target=accept, daemon=True)
        thread.start()
        with socket.create_connection(listener.getsockname(), timeout=10) as raw, client.wrap_socket(raw) as conn:
            der = conn.getpeercert(binary_form=True)
        thread.join(10)
    return der


def test_the_certificate_is_made_once_for_this_user_and_kept_its_key_theirs_alone(home, maker, monkeypatch):
    certfile, keyfile = tls.files(True)
    assert certfile == str(home / tls.FILE) and keyfile is None                # the key in the same file
    text = (home / tls.FILE).read_text()
    assert "PRIVATE KEY-----" in text and "-----BEGIN CERTIFICATE-----" in text
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(certfile).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(home).st_mode) == 0o700
    pin = tls.fingerprint(certfile)
    assert len(pin) == 64 and set(pin) <= set("0123456789abcdef")
    monkeypatch.setattr(tls, "_made", lambda: pytest.fail("a second certificate was made"))
    assert tls.files(True) == (certfile, None) and tls.fingerprint(certfile) == pin    # the same at the next start
    assert [p.name for p in home.iterdir()] == [tls.FILE]                              # nothing left beside it


def test_the_fingerprint_is_the_sha256_a_client_reads_from_the_handshake(home, maker):
    import hashlib

    certfile, keyfile = tls.files(True)
    assert hashlib.sha256(_presented(certfile, keyfile)).hexdigest() == tls.fingerprint(certfile)


def test_two_starts_at_once_keep_one_whole_pair(home, maker, monkeypatch):
    """Another start links its pair in while this one makes its own: this one serves that one, never its key beside
    the other's certificate."""
    first = tls._made()
    real = tls._made

    def made_meanwhile():
        (home / tls.FILE).write_text(first)                                   # the other start's, linked in first
        return real()

    monkeypatch.setattr(tls, "_made", made_meanwhile)
    assert tls.kept().read_text() == first
    assert [p.name for p in home.iterdir()] == [tls.FILE]


def test_with_neither_maker_it_says_how_to_have_one(home, monkeypatch):
    monkeypatch.setattr(tls, "_by_cryptography", lambda: None)
    monkeypatch.setattr(tls.shutil, "which", lambda name: None)
    with pytest.raises(ImportError, match=r"pip install cryptography - or pass tls=\(certfile, keyfile\)"):
        tls.files(True)
    assert not (home / tls.FILE).exists()


def test_a_certificate_of_your_own_is_taken_as_it_is_and_one_without_its_key_is_refused(tmp_path, maker):
    pem = tls._made()
    at = pem.index("-----BEGIN CERTIFICATE-----")
    (tmp_path / "key.pem").write_text(pem[:at])
    (tmp_path / "cert.pem").write_text(pem[at:])
    pair = (str(tmp_path / "cert.pem"), str(tmp_path / "key.pem"))
    assert tls.files((tmp_path / "cert.pem", tmp_path / "key.pem")) == pair
    with pytest.raises(ValueError, match="does not hold a certificate and its key"):
        tls.files((tmp_path / "cert.pem", None))                             # its key in no file given
    for wrong in ("cert.pem", 1, (), ("a", "b", "c")):
        with pytest.raises(ValueError, match=r"tls= is True"):
            tls.files(wrong)


def test_a_kept_certificate_that_is_damaged_is_said_with_what_to_do(home):
    home.mkdir(parents=True)
    (home / tls.FILE).write_text("not a certificate")
    with pytest.raises(ValueError, match="delete it, and the next start makes another"):
        tls.files(True)


# ── serve(tls=...) ──────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def started(monkeypatch, home, maker):
    """serve(**options) run to where it serves, then returned: (the certificate _uvicorn was given, the URL it said it
    serves at). Nothing is left running."""
    pytest.importorskip("sequence_ai.base")
    from sequence_ai.engine import serve as serving

    monkeypatch.delenv("SEQ_SERVE_TOKEN", raising=False)
    ran: list = []

    class Server:
        should_exit = False

        def __init__(self, certificate):
            self.certificate = certificate

        def run(self, sockets):
            ran.append((self.certificate, serving._url(sockets[0], tls=self.certificate is not None)))

    monkeypatch.setattr(serving, "_uvicorn", lambda app, log_level, **options: Server(options.get("certificate")))

    def start(**options):
        serving.serve(lambda observation: 0, port=0, log_level=None, **options)
        return ran[-1]
    return start


def test_serve_with_tls_prints_its_fingerprint_with_the_token_it_made(started, capsys):
    certificate, url = started(tls=True)
    pin = tls.fingerprint(certificate[0])
    assert url.startswith("https://") and certificate == tls.files(True)
    # the connect line, the address a robot on this machine reaches in it; the line after it a robot's elsewhere
    line = next(said for said in capsys.readouterr().out.strip().splitlines() if said.startswith("a robot on this"))
    assert line.startswith('a robot on this machine connects with sequence_ai.connect("https://127.0.0.1:')
    assert line.endswith(f'", fingerprint="{pin}")') and ', token="' in line


@pytest.mark.parametrize("options", [{"token": "mine-user"}, {"host": "127.0.0.1"}])
def test_serve_with_tls_and_no_token_made_prints_the_fingerprint_alone(started, capsys, options):
    certificate, url = started(tls=True, **options)
    out = capsys.readouterr().out
    assert out.strip().splitlines()[-1] == (f"serving HTTPS: its certificate's SHA-256 fingerprint is "
                                            f"{tls.fingerprint(certificate[0])}, which a robot passes as "
                                            "connect(url, fingerprint=...)")
    assert "mine-user" not in out and url.startswith("https://")


def test_serve_without_tls_is_plain_http_as_before(started, capsys):
    certificate, url = started(host="127.0.0.1")
    assert certificate is None and url.startswith("http://") and "fingerprint" not in capsys.readouterr().out


def test_a_tls_that_holds_no_certificate_is_refused_before_anything_starts(started):
    with pytest.raises(ValueError, match=r"tls= is True"):
        started(tls="cert.pem")


def test_serve_on_its_certificate_answers_a_client_that_pins_it_and_refuses_one_that_pins_another(home, maker):
    """The HTTPS serve() runs, on this machine: its ping answered over a connection pinned to its fingerprint; one
    pinned to another refused at the handshake; plain HTTP to its port is no request it answers."""
    pytest.importorskip("sequence_ai.base")
    from sequence_ai._core.pinned_tls import build_pinned_ssl_context
    from sequence_ai.engine import serve as serving
    from sequence_ai.errors import CertPinError

    certificate = tls.files(True)
    app = serving.App(lambda observation: 0)
    server = serving._uvicorn(app, "warning", certificate=certificate)
    sockets = serving._listen("127.0.0.1", 0)
    thread = threading.Thread(target=server.run, kwargs={"sockets": sockets}, daemon=True)
    thread.start()
    try:
        for _ in range(500):
            if server.started:
                break
            time.sleep(0.01)
        url = serving._url(sockets[0], tls=True)
        pinned = build_pinned_ssl_context(tls.fingerprint(certificate[0]))
        assert httpx.get(url + "/ping", verify=pinned, timeout=10).status_code == 200
        with pytest.raises(CertPinError, match="does not match the pinned fingerprint"):
            httpx.get(url + "/ping", verify=build_pinned_ssl_context("0" * 64), timeout=10)
        with pytest.raises(httpx.HTTPError):
            httpx.get(url.replace("https://", "http://") + "/ping", timeout=10)
    finally:
        server.should_exit = True
        thread.join(10)
        app.close()
