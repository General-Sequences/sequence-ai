"""
An arm with no version, as a robot keeps it: arm="name" alone (name@v2 is no arm's name); a machine that downloaded an
arm keeps running that copy - nothing asked of the platform, no key, no network - whatever is pushed after; one that
never did gets the newest; `pull` moves a machine to the newest, and `keep` (what `sequence arm push` calls) to what it
pushed. Each copy is kept under the platform it came from and whose the arm is (the scope the platform says), so the
platform's arm and an account's, two accounts', dev's and production's never mix. A copy whose files changed is never
run. A gateway of before (an answer with a version, no scope) is read too. The robot's own modules are never shadowed by
an arm's files: sys.path is left as it is.

    python -m pytest -q tests/arms/test_kept.py
"""
from __future__ import annotations

import hashlib
import http.server
import json
import sys
import threading
import warnings
from urllib.parse import parse_qs, urlsplit

import pytest

from sequence_ai.arms import robot
from sequence_ai.arms.package import pack
from sequence_ai.errors import AuthError, InvalidRequest, SequencesError
from tests.arms.robots import write_arm

pytestmark = pytest.mark.skipif(sys.version_info < (3, 10), reason="an arm runs on Python 3.10 or later")


class _Platform:
    """/v1/arms as the gateway answers it - an arm its newest content, its scope said, its package by sha256 - or,
    `old`, as an earlier one did (a version, no scope). An account's arms by its key ("Bearer sk-a": account a), the
    platform's own (`official`) with no key; each request kept with its key."""

    KEYS = {"Bearer sk-a": "a", "Bearer sk-b": "b"}

    def __init__(self, old: bool = False):
        self.arms: dict = {}              # (owner, name) -> [(data, sha)], owner None for the platform's
        self.asked: list = []
        self.old = old
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                key = self.headers.get("Authorization")
                owner.asked.append((self.path, key))
                status, headers, body = owner.answer(self.path, key)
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

    def push(self, name, folder, owner="a"):
        self.arms.setdefault((owner, name), []).append(pack(folder))
        return self.arms[(owner, name)][-1][1]

    def answer(self, path, key):
        parts = urlsplit(path)
        q = parse_qs(parts.query)
        name = parts.path.split("/")[3]
        account = self.KEYS.get(key)
        whose = [w for w in ((account,) if account else ()) + (None,) if (w, name) in self.arms]
        if not whose:
            if key is None:
                return 401, {"content-type": "application/json"}, json.dumps(
                    {"code": "unauthenticated", "detail": "missing bearer token"}).encode()
            return 404, {"content-type": "application/json"}, json.dumps(
                {"code": "not_found", "detail": f"no arm {name!r}"}).encode()
        versions = self.arms[(whose[0], name)]
        if parts.path.endswith("/package"):
            sha = q.get("sha256", [None])[0]
            n = int(q["version"][0]) if "version" in q else len(versions)
            data = next(d for d, s in versions if s == sha) if sha else versions[n - 1][0]
            return 200, {"content-type": "application/gzip"}, data
        data, sha = versions[-1]
        said = {"name": name, "sha256": sha, "bytes": len(data), "hardware": "robot.urdf",
                "owner": "platform" if whose[0] is None else "you"}
        if self.old:
            said.update(version=len(versions), package_url=f"/v1/arms/{name}/package?version={len(versions)}")
        else:
            said.update(scope="platform" if whose[0] is None else _scope(whose[0]),
                        package_url=f"/v1/arms/{name}/package?sha256={sha}")
        return 200, {"content-type": "application/json"}, json.dumps(said).encode()

    def close(self):
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def platform(tmp_path, monkeypatch):
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setenv("SEQUENCES_API_KEY", "sk-a")
    monkeypatch.setattr(sys, "path", list(sys.path))
    p = _Platform()
    yield p
    p.close()


def _scope(account):
    return "account-" + hashlib.sha256(account.encode()).hexdigest()[:20]


@pytest.mark.parametrize("ref", ["s1-user@v1", "s1-user@v12", "s1-user@latest"])
def test_an_arm_is_named_by_its_name_alone(ref):
    with pytest.raises(InvalidRequest) as refused:
        robot.parse(ref)
    said = str(refused.value)
    assert said == (f"arm={ref!r}: an arm is named by its name alone - lowercase letters, digits and dashes, 2 to 40 "
                    "of them, never a dash first: arm='s1-user'"), said
    assert robot.parse("s1-user") == "s1-user"


def test_a_machine_keeps_running_the_copy_it_downloaded_whatever_is_pushed_after_and_asks_nothing(tmp_path, platform,
                                                                                              monkeypatch):
    first = platform.push("s1-user", write_arm(tmp_path / "s1"))
    arm = robot.load("s1-user", base_url=platform.url)
    assert (arm.name, arm.sha256) == ("s1-user", first) and not hasattr(arm, "version")
    assert arm.said == {"name": "s1-user", "sha256": first}
    (tmp_path / "s1" / "calibration.json").write_text("{}")
    platform.push("s1-user", tmp_path / "s1")
    asked = len(platform.asked)
    again = robot.load("s1-user", base_url=platform.url)
    assert again.sha256 == first and len(platform.asked) == asked
    monkeypatch.delenv("SEQUENCES_API_KEY")
    url = platform.url
    platform.close()                                                     # no key, and the platform answers nothing
    assert robot.load("s1-user", base_url=url).sha256 == first
    platform.close = lambda: None


def test_a_machine_that_never_downloaded_it_gets_the_newest_and_pull_moves_one_that_did(tmp_path, platform):
    platform.push("s1-user", write_arm(tmp_path / "s1"))
    robot.load("s1-user", base_url=platform.url)
    (tmp_path / "s1" / "calibration.json").write_text("{}")
    newest = platform.push("s1-user", tmp_path / "s1")
    assert robot.load("s1-user", base_url=platform.url).sha256 != newest
    pulled = robot.pull("s1-user", base_url=platform.url)
    assert pulled.sha256 == newest
    assert robot.load("s1-user", base_url=platform.url).sha256 == newest


def test_what_a_machine_pushed_is_what_its_robots_run_next(tmp_path, platform):
    platform.push("s1-user", write_arm(tmp_path / "s1"))
    robot.load("s1-user", base_url=platform.url)
    (tmp_path / "s1" / "calibration.json").write_text("{}")
    data, sha = pack(tmp_path / "s1")
    robot.keep("s1-user", data, sha, scope="account-" + hashlib.sha256(b"a").hexdigest()[:20],
               base_url=platform.url)
    asked = len(platform.asked)
    assert robot.load("s1-user", base_url=platform.url).sha256 == sha and len(platform.asked) == asked


def test_each_platform_and_each_owner_keeps_its_own_copy(tmp_path, platform, monkeypatch):
    """dev's and production's copies never mix; two accounts' arms of one name never mix - with no key, a machine that
    keeps it for two accounts cannot say which, and says so; the platform's own arm with no key is the platform's."""
    other = _Platform()
    try:
        a = platform.push("s1-user", write_arm(tmp_path / "a"))
        write_arm(tmp_path / "b")
        (tmp_path / "b" / "calibration.json").write_text('{"b": 1}')
        b = platform.push("s1-user", tmp_path / "b", owner="b")
        assert robot.load("s1-user", base_url=platform.url).sha256 == a
        monkeypatch.setenv("SEQUENCES_API_KEY", "sk-b")
        assert robot.load("s1-user", base_url=platform.url).sha256 == b
        monkeypatch.setenv("SEQUENCES_API_KEY", "sk-a")
        assert robot.load("s1-user", base_url=platform.url).sha256 == a
        monkeypatch.delenv("SEQUENCES_API_KEY")
        asked = len(platform.asked)
        with pytest.raises(InvalidRequest, match="this machine keeps arm 's1-user' for more than one account"):
            robot.load("s1-user", base_url=platform.url)
        assert len(platform.asked) == asked
        # another platform's: its own copy, asked of it
        (tmp_path / "c").mkdir()
        write_arm(tmp_path / "c")
        (tmp_path / "c" / "calibration.json").write_text('{"c": 1}')
        c = other.push("s1-user", tmp_path / "c")
        monkeypatch.setenv("SEQUENCES_API_KEY", "sk-a")
        assert robot.load("s1-user", base_url=other.url).sha256 == c
        assert robot.load("s1-user", base_url=platform.url).sha256 == a
        # the platform's own, with no key: the platform's
        official = platform.push("franka-panda", write_arm(tmp_path / "panda", name="franka-panda"), owner=None)
        monkeypatch.delenv("SEQUENCES_API_KEY")
        assert robot.load("franka-panda", base_url=platform.url).sha256 == official
    finally:
        other.close()


def _put_aside(tmp_path, name="s1-user"):
    """Each change kept of the arm, the newest last: its files by their paths."""
    return [{p.relative_to(d).as_posix(): p.read_text() for p in sorted(d.rglob("*")) if p.is_file()}
            for d in sorted((tmp_path / "cache" / "changed" / name).glob("*"))]


@pytest.mark.parametrize("edited, said", [
    ({"calibration.json": '{"mine": 1}'}, "calibration.json"),
    ({"helpers.py": "mine = 1\n", "meshes/new.stl": "mine"}, "helpers.py and meshes/new.stl"),
    ({f"{i}.txt": "mine" for i in range(5)}, "0.txt, 1.txt and 3 more")], ids=["added", "changed", "many"])
@pytest.mark.parametrize("how", ["connect", "pull", "push"])
def test_what_was_changed_by_hand_in_a_copy_is_kept_and_said_as_the_copy_is_made_again(tmp_path, platform, edited, said,
                                                                                       how):
    """A robot's owner sets its motors' calibration.json where the arm runs from: it was deleted, and nothing said."""
    first = platform.push("s1-user", write_arm(tmp_path / "s1"))
    folder = robot.load("s1-user", base_url=platform.url).folder
    whole = {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    for name, text in edited.items():
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_text(text)
    with pytest.warns(UserWarning) as told:
        if how == "push":
            robot.keep("s1-user", pack(tmp_path / "s1")[0], first, scope=_scope("a"), base_url=platform.url)
        else:
            (robot.load if how == "connect" else robot.pull)("s1-user", base_url=platform.url)
    text, = [str(w.message) for w in told]
    assert text.startswith(f"arm s1-user: {said} changed in {folder}, "), text
    assert f"{tmp_path / 'cache' / 'changed' / 's1-user'}/" in text and 'arm="./my_arm"' in text, text
    assert _put_aside(tmp_path) == [edited]
    now = {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*")
           if p.is_file() and "__pycache__" not in p.parts}
    assert now == {rel: data for rel, data in whole.items() if "__pycache__" not in rel}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert robot.load("s1-user", base_url=platform.url).sha256 == first


def test_the_platforms_arm_changed_by_hand_says_the_command_that_writes_a_folder_of_ones_own(tmp_path, platform,
                                                                                            monkeypatch):
    monkeypatch.delenv("SEQUENCES_API_KEY")
    platform.push("s1-user", write_arm(tmp_path / "s1"), owner=None)
    folder = robot.load("s1-user", base_url=platform.url).folder
    (folder / "calibration.json").symlink_to(write_arm(tmp_path / "mine") / "robot.urdf")         # a link is one too
    with pytest.warns(UserWarning, match="calibration.json changed in ") as told:
        robot.load("s1-user", base_url=platform.url)
    assert str(told[0].message).endswith("To run it, `sequence init s1-user my_s1_user_user`, put it there and connect "
                                         'with arm="./my_s1_user_user"'), told[0].message
    kept, = (tmp_path / "cache" / "changed" / "s1-user").glob("*/calibration.json")
    assert kept.is_symlink() and (tmp_path / "mine" / "robot.urdf").is_file()


@pytest.mark.parametrize("own", ["meshes", "robot.urdf"])
def test_a_link_to_ones_own_in_a_copy_is_said_and_kept(tmp_path, platform, own):
    """A folder, or a file that still reads as the pushed one does: taken out with nothing said, the robot goes on with
    what was pushed, and its owner believes it follows their own."""
    first = platform.push("s1-user", write_arm(tmp_path / "s1"))
    folder = robot.load("s1-user", base_url=platform.url).folder
    mine = write_arm(tmp_path / "mine") / own
    (folder / own).rename(tmp_path / "as_pushed")
    (folder / own).symlink_to(mine)
    with pytest.warns(UserWarning, match=f"arm s1-user: {own} changed in "):
        assert robot.load("s1-user", base_url=platform.url).sha256 == first
    kept, = (tmp_path / "cache" / "changed" / "s1-user").glob(f"*/{own}")
    assert kept.is_symlink() and mine.exists()                              # the link, and never what it points to
    assert (folder / own).exists() and not (folder / own).is_symlink()


def test_a_copy_that_only_lacks_files_is_made_again_with_nothing_said(tmp_path, platform, recwarn):
    first = platform.push("s1-user", write_arm(tmp_path / "s1"))
    folder = robot.load("s1-user", base_url=platform.url).folder
    (folder / "helpers.py").unlink()
    assert robot.load("s1-user", base_url=platform.url).sha256 == first and (folder / "helpers.py").is_file()
    assert _put_aside(tmp_path) == [] and not recwarn.list


def test_a_copy_changed_here_and_no_way_to_download_it_says_what_keeps_it_from_running(tmp_path, platform, monkeypatch):
    platform.push("s1-user", write_arm(tmp_path / "s1"))
    folder = robot.load("s1-user", base_url=platform.url).folder
    (folder / "arm.py").write_text("mine = 1\n")
    with monkeypatch.context() as m:
        m.delenv("SEQUENCES_API_KEY")
        with pytest.raises(AuthError, match="no key") as refused:
            robot.load("s1-user", base_url=platform.url)
    assert refused.value.hint.startswith(f"arm.py changed in {folder}, "), refused.value.hint
    assert "set SEQUENCES_API_KEY" in refused.value.hint
    platform.close()
    with pytest.raises(SequencesError) as unreached:
        robot.load("s1-user", base_url=platform.url)
    assert f"arm.py changed in {folder}, " in str(unreached.value)
    assert (folder / "arm.py").read_text() == "mine = 1\n" and _put_aside(tmp_path) == []


def test_two_programs_that_connect_at_once_to_a_copy_changed_by_hand_both_connect(tmp_path, platform, monkeypatch):
    """Each robot of a cell runs a program of its own, started together: the other one moved the file first."""
    first = platform.push("s1-user", write_arm(tmp_path / "s1"))
    folder = robot.load("s1-user", base_url=platform.url).folder
    (folder / "calibration.json").write_text("mine")
    move = robot.os.replace

    def second(source, to):
        if str(source).endswith("calibration.json"):
            move(source, to)                                       # the other program's
        move(source, to)
    monkeypatch.setattr(robot.os, "replace", second)
    with pytest.warns(UserWarning, match="calibration.json changed in "):
        assert robot.load("s1-user", base_url=platform.url).sha256 == first
    assert _put_aside(tmp_path) == [{"calibration.json": "mine"}]


def test_bytes_that_are_not_what_was_pushed_move_nothing_of_the_copy(tmp_path, platform):
    first = platform.push("s1-user", write_arm(tmp_path / "s1"))
    folder = robot.load("s1-user", base_url=platform.url).folder
    (folder / "arm.py").write_text("mine = 1\n")
    with pytest.raises(ValueError, match="not unpacked"):
        robot.keep("s1-user", b"another", first, scope=_scope("a"), base_url=platform.url)
    assert (folder / "arm.py").read_text() == "mine = 1\n" and _put_aside(tmp_path) == []


def test_an_arm_that_writes_into_its_own_folder_at_each_run_keeps_the_newest_changes_alone(tmp_path, platform,
                                                                                          monkeypatch):
    platform.push("s1-user", write_arm(tmp_path / "s1"))
    folder = robot.load("s1-user", base_url=platform.url).folder
    clock = iter(range(100))
    monkeypatch.setattr(robot.time, "strftime", lambda form: f"20261223-{next(clock):06d}")
    for run in range(23):
        (folder / "log.txt").write_text(str(run))
        with pytest.warns(UserWarning, match="log.txt changed"):
            robot.load("s1-user", base_url=platform.url)
    assert [files["log.txt"] for files in _put_aside(tmp_path)] == [str(run) for run in range(3, 23)]


def test_a_gateway_of_before_is_read_its_version_left_unsaid(tmp_path, monkeypatch):
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setenv("SEQUENCES_API_KEY", "sk-a")
    old = _Platform(old=True)
    try:
        sha = old.push("s1-user", write_arm(tmp_path / "s1"))
        arm = robot.load("s1-user", base_url=old.url)
        assert arm.sha256 == sha and arm.said == {"name": "s1-user", "sha256": sha}
        monkeypatch.delenv("SEQUENCES_API_KEY")
        url = old.url
        old.close()
        old.close = lambda: None
        assert robot.load("s1-user", base_url=url).sha256 == sha
    finally:
        old.close()


def test_an_arm_leaves_sys_path_as_it_is_and_the_robots_own_modules_its_own(tmp_path, platform, monkeypatch):
    """An arm whose arm.py imports a `config` beside it, and a robot with a `config` of its own: the arm gets its file,
    the robot its own, imported before the arm or after; sys.path is never changed."""
    folder = write_arm(tmp_path / "s1", arm_py=__import__("tests.arms.robots", fromlist=["ARM_PY"]).ARM_PY
                       .replace("from helpers import scale", "from helpers import scale\nfrom config import GAIN_USER"))
    (folder / "config.py").write_text("GAIN_USER = 'the arm'\n")
    own = tmp_path / "robot"
    own.mkdir()
    (own / "config.py").write_text("GAIN_USER = 'the robot'\n")
    platform.push("s1-user", folder)
    sys.path.insert(0, str(own))
    monkeypatch.delitem(sys.modules, "config", raising=False)
    before = list(sys.path)
    arm = robot.load("s1-user", base_url=platform.url)
    assert sys.path == before
    assert arm.module.GAIN_USER == "the arm"
    import config

    assert config.GAIN_USER == "the robot"
    sys.modules.pop("config", None)


def test_pull_says_the_copy_it_moved_from_and_asks_a_key_of_an_accounts_arm_to_pull_it(tmp_path, platform,
                                                                                         monkeypatch):
    """pull() says the copy this machine ran before (None where it kept none); with no key, an arm of an account's is
    refused saying the key pulls it."""
    first = platform.push("s1-user", write_arm(tmp_path / "s1"))
    assert robot.pull("s1-user", base_url=platform.url).was is None
    (tmp_path / "s1" / "calibration.json").write_text("{}")
    newest = platform.push("s1-user", tmp_path / "s1")
    pulled = robot.pull("s1-user", base_url=platform.url)
    assert (pulled.sha256, pulled.was) == (newest, first)
    assert robot.pull("s1-user", base_url=platform.url).was == newest
    monkeypatch.delenv("SEQUENCES_API_KEY")
    with pytest.raises(AuthError) as refused:
        robot.pull("s1-user", base_url=platform.url)
    said = str(refused.value)
    assert "set SEQUENCES_API_KEY (or pass api_key=) to pull it" in said and "first download" not in said, said


def test_what_a_machine_pushed_to_a_gateway_of_before_is_kept_by_its_keys_mark(tmp_path, monkeypatch):
    """A push's answer from a gateway of before says no scope: keep(scope=None) keeps the copy by the key's mark, as
    load() keeps one it downloads from such a gateway - run with that key and with none; with no key, refused."""
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setenv("SEQUENCES_API_KEY", "sk-a")
    old = _Platform(old=True)
    try:
        old.push("s1-user", write_arm(tmp_path / "s1"))
        robot.load("s1-user", base_url=old.url)
        (tmp_path / "s1" / "calibration.json").write_text("{}")
        data, sha = pack(tmp_path / "s1")
        robot.keep("s1-user", data, sha, scope=None, base_url=old.url)
        asked = len(old.asked)
        assert robot.load("s1-user", base_url=old.url).sha256 == sha and len(old.asked) == asked
        monkeypatch.delenv("SEQUENCES_API_KEY")
        assert robot.load("s1-user", base_url=old.url).sha256 == sha
        with pytest.raises(ValueError, match="no key"):
            robot.keep("s1-user", data, sha, scope=None, base_url=old.url)
    finally:
        old.close()


def test_copies_kept_by_a_keys_mark_are_its_accounts_once_the_platform_says_whose(tmp_path, monkeypatch):
    """A machine that ran arms from a gateway of before (no scope said: each copy kept by the key's mark), then pulls
    from one that says the account: what the mark kept is that account's - one scope, so a robot with no key runs
    each, never refused as two accounts'."""
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setenv("SEQUENCES_API_KEY", "sk-a")
    p = _Platform(old=True)
    try:
        p.push("s1-user", write_arm(tmp_path / "s1"))
        other = p.push("s2-user", write_arm(tmp_path / "s2", name="s2-user"))
        robot.load("s1-user", base_url=p.url)
        robot.load("s2-user", base_url=p.url)
        p.old = False                                            # the gateway says whose from now on
        (tmp_path / "s1" / "calibration.json").write_text("{}")
        newest = p.push("s1-user", tmp_path / "s1")
        assert robot.pull("s1-user", base_url=p.url).sha256 == newest
        monkeypatch.delenv("SEQUENCES_API_KEY")
        asked = len(p.asked)
        assert robot.load("s1-user", base_url=p.url).sha256 == newest
        assert robot.load("s2-user", base_url=p.url).sha256 == other
        assert len(p.asked) == asked
    finally:
        p.close()


def test_a_gateway_of_before_after_one_that_said_whose_keeps_the_copies_under_that_account(tmp_path, monkeypatch):
    """A key whose account the platform said once, then a gateway of before (no scope said): the copies it pulls and
    keeps are that account's still - one scope, so a robot with no key runs them."""
    monkeypatch.setattr(robot, "cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setenv("SEQUENCES_API_KEY", "sk-a")
    p = _Platform()
    try:
        p.push("s1-user", write_arm(tmp_path / "s1"))
        robot.load("s1-user", base_url=p.url)
        p.old = True
        (tmp_path / "s1" / "calibration.json").write_text("{}")
        newest = p.push("s1-user", tmp_path / "s1")
        assert robot.pull("s1-user", base_url=p.url).sha256 == newest
        (tmp_path / "s1" / "calibration.json").write_text('{"again": 1}')
        data, sha = pack(tmp_path / "s1")
        robot.keep("s1-user", data, sha, scope=None, base_url=p.url)
        monkeypatch.delenv("SEQUENCES_API_KEY")
        assert robot.load("s1-user", base_url=p.url).sha256 == sha
    finally:
        p.close()


def test_drop_deletes_this_machines_copy_of_an_accounts_arm_and_its_files(tmp_path, platform):
    """drop() - what `sequence arm rm` calls: this machine's copy of the key's account's arm gone, its files with it;
    another arm's copy left as it is; None where none is kept; a name written with a version refused. kept() says
    the copy there is, deleting nothing."""
    a = platform.push("s1-user", write_arm(tmp_path / "s1"))
    platform.push("s2-user", write_arm(tmp_path / "s2", name="s2-user"))
    robot.load("s1-user", base_url=platform.url)
    b = robot.load("s2-user", base_url=platform.url).sha256
    assert robot.kept("s1-user", base_url=platform.url) == a           # kept() reads it, deleting nothing
    assert robot.drop("s1-user", base_url=platform.url) == a
    assert robot.drop("s1-user", base_url=platform.url) is None and robot.kept("s1-user", base_url=platform.url) is None
    assert not (tmp_path / "cache" / a).exists() and (tmp_path / "cache" / b).is_dir()
    asked = len(platform.asked)
    assert robot.load("s2-user", base_url=platform.url).sha256 == b and len(platform.asked) == asked
    with pytest.raises(InvalidRequest, match="an arm is named by its name alone"):
        robot.drop("s1-user@v1", base_url=platform.url)
