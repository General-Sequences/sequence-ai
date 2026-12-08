"""
sequence_ai.arms.robot.load: an arm by its name alone, read from the platform's arms alone, its package downloaded
with the account's key (sent to the platform's host alone, never where it redirects), checked by its sha256 before a
byte of it is written, kept by that sha256 so the same files are downloaded once, and its one @seq.arm class made with
no arguments. An arm with no package, bytes that are not its sha256's, more bytes than it said or an arm.py that names
another arm are refused, never run.

    python -m pytest -q tests/arms/test_robot.py
"""
from __future__ import annotations

import http.server
import json
import sys
import threading
from urllib.parse import parse_qs, urlsplit

import pytest

from sequence_ai.arms import robot
from sequence_ai.arms.package import pack
from sequence_ai.errors import AuthError, InternalError, InvalidRequest, MissingPackage, NotFound
from tests.arms.robots import write_arm

# an arm runs its own code, which imports seq: Python 3.10 or later. On 3.9 robot.load refuses before anything is
# asked, which test_a_robot_on_python_3_9_is_told_an_arm_needs_3_10_before_anything_is_asked shows on any Python.
pytestmark = pytest.mark.skipif(sys.version_info < (3, 10), reason="an arm runs on Python 3.10 or later")


class _Server:
    """One HTTP server on a port of its own: each request's path and Authorization header, and `answer(path)`, its
    (status, headers, body)."""

    def __init__(self, answer):
        self.asked, owner = [], self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                owner.asked.append((self.path, self.headers.get("Authorization")))
                owner.key = self.headers.get("Authorization")
                status, headers, body = answer(self.path)
                self.send_response(status)
                for k, v in {"content-length": str(len(body)), **headers}.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"

    def close(self):
        self.http.shutdown()
        self.http.server_close()


class _Platform:
    """The platform's arms: each version of each name its package's (bytes, sha256), GET /v1/arms/{name} answered as the
    shared interface says, its package on GET /v1/arms/{name}/package - or, `elsewhere`, redirected to another host."""

    def __init__(self):
        self.versions: dict = {}           # name -> [(data, sha)], version n at index n-1
        self.said: dict = {}               # name -> fields said over the answer's own
        self.elsewhere = False
        # the platform's own arms, which a robot with no key reads too: any other is refused 401 without a key
        self.official: set = set()
        self.key = None                    # the Authorization header of the request being answered
        self.files = _Server(self._file)
        self.api = _Server(self._api)
        self.url = self.api.url

    def push(self, name, folder):
        self.versions.setdefault(name, []).append(pack(folder))
        return len(self.versions[name])

    def _api(self, path):
        self.key = self.api.key
        parts = urlsplit(path)
        version = parse_qs(parts.query).get("version", [None])[0]
        segments = parts.path.split("/")                         # "", "v1", "arms", name[, "package"]
        name = segments[3]
        if not self.key and name not in self.official:
            return 401, {"content-type": "application/json"}, json.dumps(
                {"code": "unauthenticated", "detail": "the platform's own arms are read with no key; any other arm "
                 "with its account's key"}).encode()
        if name not in self.versions:
            return 404, {"content-type": "application/json"}, json.dumps(
                {"code": "not_found", "detail": f"no arm {name}", "details": {"reason": "unknown_arm"}}).encode()
        n = int(version) if version else len(self.versions[name])
        data, sha = self.versions[name][n - 1]
        if segments[4:] == ["package"]:
            if self.elsewhere:
                return 302, {"location": f"{self.files.url}/arms/{name}/{n}.tar.gz"}, b""
            return 200, {"content-type": "application/gzip"}, data
        said = {"name": name, "version": n, "sha256": sha, "bytes": len(data), "hardware": "robot.urdf",
                "owner": "you", "created_at": "2026-12-07T01:02:03Z",
                "package_url": f"/v1/arms/{name}/package?version={n}", **self.said.get(name, {})}
        return 200, {"content-type": "application/json"}, json.dumps(said).encode()

    def _file(self, path):
        _, _, name, file = path.split("/")
        data, _ = self.versions[name][int(file.split(".")[0]) - 1]
        return 200, {"content-type": "application/gzip"}, data

    def close(self):
        self.api.close()
        self.files.close()


@pytest.fixture
def platform(tmp_path, monkeypatch):
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setenv("SEQUENCES_API_KEY", "sk-test")
    p = _Platform()
    yield p
    p.close()


def _packages(platform):
    return [path for path, _ in platform.api.asked if "/package" in path] + [p for p, _ in platform.files.asked]


@pytest.mark.parametrize("ref", ["s1-user", "ab", "a" * 40])
def test_a_name_is_read(ref):
    assert robot.parse(ref) == ref


@pytest.mark.parametrize("ref", ["S1-user", "-s1", "s", "s1-user@3", "s1-user@v0", "s1-user@v3", "s1-user@latest",
                                 "so101:2", "left+right", "s1-user@v1@v2", "", 7, None, {"card": {}}])
def test_anything_else_is_refused_before_anything_is_asked(ref):
    with pytest.raises(InvalidRequest, match="arm"):
        robot.parse(ref)


@pytest.mark.parametrize("ref", ["arx-x5:2", "piper:2", "so101:2@v3"])
def test_a_pairs_name_of_before_says_how_a_robot_with_two_arms_is_written_now(ref):
    """A pair's name of sequence-ai 0.70.0 and before, "<id>:2", is refused before anything is asked, saying what took
    its place: any robot is one URDF, so a robot with two arms is one arm whose URDF holds both, its folder pushed and
    its name connected with - where the rule for a name alone left the robot nothing to do next."""
    with pytest.raises(InvalidRequest) as refused:
        robot.parse(ref)
    said = str(refused.value)
    assert said.startswith(f"arm={ref!r}: a pair's name, <id>:2, is gone since sequence-ai 0.71.0"), said
    assert "any robot is one URDF: two arms are two in its robot_description" in said, said
    assert "A robot with two arms is one arm, its URDF holding both" in said, said
    assert "sequence arm push <folder>" in said and "connect with its name" in said, said


def test_the_newest_is_loaded_and_made_with_no_arguments(tmp_path, platform):
    """Here against a gateway of before, which says a version and no scope: the newest content, its version unsaid."""
    folder = write_arm(tmp_path / "s1")
    platform.push("s1-user", folder)
    folder.joinpath("helpers.py").write_text("def scale(v):\n    return 10 * v\n")
    platform.push("s1-user", folder)
    arm = robot.load("s1-user", base_url=platform.url)
    assert arm.name == "s1-user" and not hasattr(arm, "version")
    assert arm.sha256 == platform.versions["s1-user"][1][1]
    assert arm.said == {"name": "s1-user", "sha256": arm.sha256}
    assert arm.folder == tmp_path / "cache" / arm.sha256
    native = arm.observation({"joints_user": [1.0, 2.0]})
    assert native["state_user"] == [2.0, 4.0] or native["state_user"] == [10.0, 20.0]
    assert native["robot_description"]["root"] == "chassis"
    assert arm.action([0.5], {"joints_user": [1.0]}) == {"command_user": [0.5], "state_user": {"joints_user": [1.0]}}
    assert [path for path, _ in platform.api.asked] == ["/v1/arms/s1-user", "/v1/arms/s1-user/package?version=2"]
    assert {key for _, key in platform.api.asked} == {"Bearer sk-test"}


def test_a_package_elsewhere_is_followed_without_the_key(tmp_path, platform):
    platform.push("s1-user", write_arm(tmp_path / "s1"))
    platform.elsewhere = True
    arm = robot.load("s1-user", base_url=platform.url)
    assert arm.sha256 == platform.versions["s1-user"][0][1]
    assert platform.api.asked[-1] == ("/v1/arms/s1-user/package?version=1", "Bearer sk-test")
    assert platform.files.asked == [("/arms/s1-user/1.tar.gz", None)]    # never the key to another host


def test_a_package_path_goes_under_the_platforms_address_as_its_requests_do(monkeypatch):
    import httpx

    sent = []

    class Answer:
        status_code, headers, is_redirect = 200, {}, False

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_bytes(self):
            return iter([b"abc"])

    monkeypatch.setattr(httpx, "stream", lambda method, url, **kw: sent.append((url, kw["headers"])) or Answer())
    assert robot._download("https://gs.example/api/", "sk-test", "/v1/arms/a-user/package?version=1", 3, None) == b"abc"
    assert robot._download("https://gs.example", None, "https://files.example/a.tar.gz", 3, None) == b"abc"
    assert [url for url, _ in sent] == ["https://gs.example/api/v1/arms/a-user/package?version=1",
                                        "https://files.example/a.tar.gz"]
    assert sent[0][1]["Authorization"] == "Bearer sk-test" and "Authorization" not in sent[1][1]


def test_a_redirect_down_from_https_or_off_http_is_not_followed(monkeypatch):
    import httpx

    sent = []

    class Answer:
        def __init__(self, location):
            self.status_code, self.headers, self.is_redirect = 302, {"location": location}, True

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    for location in ("http://files.example/a.tar.gz", "ftp://files.example/a.tar.gz", "file:///etc/passwd"):
        monkeypatch.setattr(httpx, "stream",
                            lambda method, url, to=location, **kw: sent.append(url) or Answer(to))
        with pytest.raises(InternalError, match="was redirected from https:// to .*: not followed"):
            robot._download("https://api.example", "sk-test", "/v1/arms/a-user/package?version=1", 10, None)
    assert sent == ["https://api.example/v1/arms/a-user/package?version=1"] * 3


def test_bytes_that_are_not_the_versions_sha256_are_never_written_nor_run(tmp_path, platform):
    platform.push("s1-user", write_arm(tmp_path / "s1"))
    data, sha = platform.versions["s1-user"][0]
    platform.versions["s1-user"][0] = (data[:-1] + bytes([data[-1] ^ 1]), sha)
    with pytest.raises(ValueError, match="not the .* it was named by"):
        robot.load("s1-user", base_url=platform.url)
    assert not (tmp_path / "cache" / sha).exists()


def test_more_bytes_than_the_version_says_are_not_read_on(tmp_path, platform):
    platform.push("s1-user", write_arm(tmp_path / "s1"))
    platform.said["s1-user"] = {"bytes": 10}
    with pytest.raises(InternalError, match="more than the 10 bytes"):
        robot.load("s1-user", base_url=platform.url)


def test_an_arm_with_no_package_says_to_push_it_again(tmp_path, platform):
    platform.push("old-user", write_arm(tmp_path / "old"))
    platform.said["old-user"] = {"package_url": None, "bytes": None, "hardware": None}
    with pytest.raises(InvalidRequest, match="arm old-user has no files to download .*sequence arm push"):
        robot.load("old-user", base_url=platform.url)
    assert _packages(platform) == []


@pytest.mark.parametrize("said, words", [({"sha256": "../../../.zshrc"}, "no sha256"),
                                         ({"name": "other-user"}, "is not that arm's")])
def test_an_answer_that_is_not_the_arms_is_refused(tmp_path, platform, said, words):
    platform.push("s1-user", write_arm(tmp_path / "s1"))
    platform.said["s1-user"] = said
    with pytest.raises(InternalError, match=words):
        robot.load("s1-user", base_url=platform.url)
    assert not (tmp_path / "cache").exists()


def test_an_arm_the_platform_does_not_have_is_not_found(platform):
    with pytest.raises(NotFound, match="no arm ghost-user"):
        robot.load("ghost-user", base_url=platform.url)


def test_an_arm_py_that_names_another_arm_is_refused(tmp_path, platform):
    platform.push("s1-user", write_arm(tmp_path / "s1", "another-user"))
    with pytest.raises(InvalidRequest, match="names its arm another-user"):
        robot.load("s1-user", base_url=platform.url)


def test_a_robot_on_python_3_9_is_told_an_arm_needs_3_10_before_anything_is_asked(monkeypatch, platform):
    import sys

    monkeypatch.setattr(sys, "version_info", (3, 9, 18, "final", 0))
    with pytest.raises(MissingPackage, match="needs Python 3.10 or later \\(this is 3.9\\)"):
        robot.load("s1-user", base_url=platform.url)
    assert platform.api.asked == []


def test_a_robot_with_no_key_is_told_why_an_arm_of_its_own_needs_one_and_how_to_go_without(tmp_path, monkeypatch,
                                                                                          platform):
    """An arm of the account's, with no key and none kept here: asked of the platform with none (it answers its own
    arms alone), and refused saying to set the key for its first download, after which the machine keeps it and its
    robots run it with no key and no network."""
    platform.push("s1-user", write_arm(tmp_path / "s1"))
    monkeypatch.delenv("SEQUENCES_API_KEY")
    with pytest.raises(AuthError) as refused:
        robot.load("s1-user", base_url=platform.url)
    said = str(refused.value)
    assert said.startswith("arm='s1-user': with no key the platform hands a robot its own arms alone, and it did not "
                           "hand this one (the platform's own arms are read with no key"), said
    assert "set SEQUENCES_API_KEY (or pass api_key=) for its first download: this machine keeps it then" in said, said
    assert "@v" not in said and "version" not in said and "pin" not in said, said
    assert {key for _, key in platform.api.asked} == {None}


def test_one_of_the_platforms_own_arms_is_read_and_downloaded_with_no_key(tmp_path, monkeypatch, platform):
    platform.push("franka-panda", write_arm(tmp_path / "panda", name="franka-panda"))
    platform.official.add("franka-panda")
    monkeypatch.delenv("SEQUENCES_API_KEY")
    arm = robot.load("franka-panda", base_url=platform.url)
    assert (arm.name, arm.sha256) == ("franka-panda", platform.versions["franka-panda"][0][1])
    assert {key for _, key in platform.api.asked} == {None}
