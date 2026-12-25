# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
How serve() (sequence_ai/engine/serve.py) answers an act that fails, as the hosted platform's workers answer it, so a
robot's code handles an error the same on either: 400 invalid_request, with its reason, where the episode's
observations are not what the policy reads - none came yet, one does not read, one holds a key of the platform's, or
the policy refuses it - and 500 policy_error, with the exception's type and message, where the policy raised. Of a
plain function and of a @seq.policy class alike; in a batch, only the act that fails; and no act is answered from before
an observation that failed - refused, unreadable, never handed over, or more than a server keeps of one - until its
robot ends the episode, whatever the server still keeps of it: of a function, of a class, and of one that keeps its
episodes' state from what its observe function was handed.

    python -m pytest -q tests/engine/test_serve_refusals.py
"""
from __future__ import annotations

import asyncio
import importlib.util
import itertools
import json
import os
import subprocess
import sys
import sysconfig
import threading
from pathlib import Path

import pytest

pytest.importorskip("sequence_ai.base")         # serve() takes each robot's stream, which needs sequence-base

from sequence_ai.base import SeqFlags  # noqa: E402
from sequence_ai.base.codec import marked  # noqa: E402
from sequence_ai.engine.convert import ConversionError  # noqa: E402
from sequence_ai.engine.data_plane import Refused  # noqa: E402
from sequence_ai.engine.failed import FailedEpisodes  # noqa: E402
from sequence_ai.engine.obs_format import EPISODES_KEPT  # noqa: E402
from sequence_ai.engine.serve import App  # noqa: E402
from sequence_ai.engine.stack import Unstackable  # noqa: E402
from sequence_ai.network import frames, msgpack_io  # noqa: E402
from tests.engine.test_episodes import _copy  # noqa: E402
from tests.engine.test_serve import _ACT, _OBSERVE, _request, _run  # noqa: E402

_EPISODES = itertools.count()
# a Depth item of a version this does not read, which says so; and one without its dtype, which breaks its decoder
UNREADABLE = {marked.MARK: "depth", "v": marked.VERSION + 1}
BROKEN = {marked.MARK: "depth", "v": marked.VERSION, "codec": "zstd-xor", "shape": [2, 2], "data": b""}


class GripperStuck(Exception):
    """An exception of a policy's own."""


def _open(how, camera):
    """A camera a robot sent as bytes, opened as a policy opens one."""
    if how == "lets it through":
        frames.screen(camera)
    if how == "decodes it":
        frames.decode(camera)
    try:
        frames.screen(camera)
    except frames.PictureRefused as why:
        if how == "says it in its own words":              # as the official templates do
            raise ValueError(f"camera `wrist` is refused: {why}") from None
        if how == "says it without from":
            raise ValueError(f"camera `wrist` is refused: {why}")  # noqa: B904 - as many a policy writes it
        if how == "says it twice over":
            try:
                raise ValueError(f"wrist: {why}") from why
            except ValueError as mine:
                raise ValueError(f"camera `wrist` is refused: {mine}") from mine
        if how == "slips as it goes on without it":
            return int("the last picture")
        raise RuntimeError("the picture to use in its place is not loaded") from why


def _do(what, x):
    """What an observation asks of the policy: an answer, or to fail in the way it names."""
    if what.startswith("open: "):
        _open(what[len("open: "):], x)
    if what == "refuse":                     # as a policy's own check of its robot does
        raise ConversionError("`robot` is 'so101', not 'arx_x5'")
    if what == "raise a built-in":
        raise ValueError("joint 3 is out of range")
    if what == "raise its own":
        raise GripperStuck("the gripper is stuck")
    if what == "raise with no message":
        raise RuntimeError()
    if what == "raise at length":
        raise ValueError("long " * 2000)
    if what == "stack":                      # as a batch whose acts cannot be one does
        raise Unstackable("at state, arrays of shapes (3,), (4, 2) cannot be one batch")
    if what == "answer what cannot be sent":
        return {"actions": 2 ** 70}
    return {"x": x}


class _Class:
    """A class whose act function reads its episode's latest observation, its keys by name."""

    def begin_or_end(self, episode):
        if episode.phase == "start" and episode.id.startswith("begin-fails"):
            raise GripperStuck("no arm is free")

    def act(self, do_user, x_user):
        return _do(do_user, x_user)


class _Observing:
    """A class that keeps its episode's state from its observe function, and answers from that alone."""

    def see(self, obs, episode):
        episode.state["x_user"] = _do(obs["do_user"], obs["x_user"])["x"]

    def act(self, episode):
        return {"x": episode.state.get("x_user", "an empty state")}


def _app(kind: str) -> App:
    if kind == "function":
        return App(lambda o: _do(o["do_user"], o["x_user"]))
    if kind == "class that observes":
        copy = _copy(_Observing, {SeqFlags.INFER: "act", SeqFlags.OBSERVE: "see"})
        return App(copy.call, copy=copy, batch=copy.batch)
    copy = _copy(_Class, {SeqFlags.INFER: "act", SeqFlags.ON_EPISODE: "begin_or_end"})
    return App(copy.call, copy=copy, batch=copy.batch)


async def _post(app: App, episode: str, frames: list, first: int = 0) -> None:
    """`frames` posted as a robot sends them, the first of them its episode's observation `first`."""
    for seq, inputs in enumerate(frames, first):
        body = msgpack_io.pack({"episode_id": episode, "frames": [{"seq": seq, "inputs": inputs}], "skipped": []})
        status, _, said = await _request(app, "POST", "/observe", body, headers=_OBSERVE)
        assert status == 200, said


async def _act(app: App, episode: str, seq: int) -> tuple:
    """The act after `seq` observations: (200, its outputs), or (its status, what its body says)."""
    call = json.dumps({"call": "act", "episode_id": episode, "seq": seq}).encode()
    status, headers, body = await _request(app, "POST", "/act", call, headers=_ACT)
    if status == 200:
        return status, msgpack_io.unpack(body)["outputs"]
    assert headers["content-type"] == "application/json", body
    return status, json.loads(body)


def _asked(kind: str, frames: list, episode: "str | None" = None) -> tuple:
    """The act after `frames` of an episode, and then one of a new episode, which the first holds nothing up of."""
    episode = episode or f"e-{next(_EPISODES)}"

    async def go():
        app = _app(kind)
        try:
            await _post(app, episode, frames)
            answer = await _act(app, episode, len(frames))
            await _post(app, "e-next", [{"do_user": "answer", "x_user": 9}])
            return answer, await _act(app, "e-next", 1)
        finally:
            app.close()

    (status, said), after = _run(go())
    assert after == (200, {"x": 9})
    return status, said


FINE = {"do_user": "answer", "x_user": 1}
KINDS = ["function", "class"]
EVERY_KIND = [*KINDS, "class that observes"]


# ── the robot's: 400, with its reason ──────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("frames, reason, said", [
    ([], "no_observation", "episode e-asked has no observation yet: observe(x) before act()"),
    ([{**FINE, "seq.x": 1}], "reserved_key", 'frame 0 was refused: "seq.x" is the platform\'s: keys that start with '
                                             '"seq." cannot be observed, so name it something else'),
    ([FINE, {**FINE, "x_user": UNREADABLE}], "observation", "frame 1 was refused: not a marked item of version "),
    ([{"do_user": "refuse", "x_user": 1}], "observation", "`robot` is 'so101', not 'arx_x5'"),
], ids=["none yet", "a key of the platform's", "one that does not read", "one the policy refuses"])
def test_an_act_whose_observations_are_not_what_its_policy_reads_is_a_400_with_its_reason(
        kind, frames, reason, said, caplog):
    with caplog.at_level("WARNING", logger="sequence_ai.serve"):
        status, refused = _asked(kind, frames, "e-asked")
    assert (status, refused["code"], refused["retryable"]) == (400, "invalid_request", False), refused
    assert refused["details"] == {"reason": reason} and refused["detail"].startswith(said), refused
    assert not [r for r in caplog.records if r.exc_info], "a robot's error is no traceback in the server's log"


@pytest.mark.parametrize("bad, reason, said", [
    ({**FINE, "seq.x": 1}, "reserved_key", 'frame 1 was refused: "seq.x" is the platform\'s: '),
    ({**FINE, "x_user": UNREADABLE}, "observation", "frame 1 was refused: not a marked item of version "),
    ({"do_user": "refuse", "x_user": 1}, "observation", "frame 1 was refused: `robot` is 'so101', not 'arx_x5'"),
], ids=["a key of the platform's", "one that does not read", "one the policy refuses"])
def test_a_policy_with_an_observe_function_refuses_them_the_same_way(bad, reason, said, caplog):
    """An item that did not read never came to its observe function, and its robot was told that function raised."""
    with caplog.at_level("WARNING", logger="sequence_ai.serve"):
        status, refused = _asked("class that observes", [FINE, bad])
    assert (status, refused["code"], refused["details"]) == (400, "invalid_request", {"reason": reason}), refused
    assert refused["detail"].startswith(said), refused
    assert not [r for r in caplog.records if r.exc_info], "a robot's error is no traceback in the server's log"


@pytest.mark.parametrize("frame, said", [
    ({"do_user": "answer"}, "_Class.act takes its inputs by name (do_user, x_user), and these lack 'x_user'"),
    ({**FINE, "y_user": 2}, "_Class.act takes its inputs by name (do_user, x_user), and these hold 'y_user', which it "
                            "takes no argument for"),
], ids=["lacks a key", "holds another"])
def test_an_observation_without_the_keys_a_class_reads_by_name_is_a_400_that_names_them(frame, said):
    status, refused = _asked("class", [frame])
    assert (status, refused["code"], refused["details"], refused["detail"]) == (
        400, "invalid_request", {"reason": "observation"}, said)


GIF = b"GIF89a" + bytes(32)
REFUSED = "not a JPEG or PNG image"


@pytest.mark.parametrize("kind", EVERY_KIND)
@pytest.mark.parametrize("how, said", [
    ("lets it through", REFUSED), ("decodes it", REFUSED),
    ("says it in its own words", f"camera `wrist` is refused: {REFUSED}"),
    ("says it without from", f"camera `wrist` is refused: {REFUSED}"),
    ("says it twice over", f"camera `wrist` is refused: wrist: {REFUSED}"),
])
def test_a_camera_the_policy_refuses_is_its_robots_a_400_in_the_policys_words(kind, how, said, caplog):
    """The robot sent the picture, so it is the robot's to put right, whoever's words say so: the refusal frames.screen
    or frames.decode raised, or a ValueError of the policy's own raised over it. It was a 500, the policy's failure."""
    with caplog.at_level("WARNING", logger="sequence_ai.serve"):
        status, refused = _asked(kind, [{"do_user": f"open: {how}", "x_user": GIF}])
    assert (status, refused["code"], refused["details"]) == (400, "invalid_request", {"reason": "observation"}), refused
    assert refused["detail"] == (f"frame 0 was refused: {said}" if kind == "class that observes" else said)
    assert not [r for r in caplog.records if r.exc_info], "a robot's error is no traceback in the server's log"


@pytest.mark.parametrize("kind", EVERY_KIND)
@pytest.mark.parametrize("how, said", [
    ("goes on without it", "the picture to use in its place is not loaded"),
    ("slips as it goes on without it", "invalid literal for int() with base 10: 'the last picture'"),   # a ValueError
])
def test_what_goes_wrong_once_the_policy_has_refused_a_camera_is_the_policys_own(kind, how, said, caplog):
    with caplog.at_level("WARNING", logger="sequence_ai.serve"):
        status, refused = _asked(kind, [{"do_user": f"open: {how}", "x_user": GIF}])
    assert (status, refused["code"]) == (500, "policy_error")
    assert said in refused["detail"]
    assert [r for r in caplog.records if r.exc_info], "its traceback is in the server's log"


# ── the policy's: 500, with what it raised ─────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("what, said, exception", [
    ("raise a built-in", "ValueError: joint 3 is out of range",
     {"type": "ValueError", "message": "joint 3 is out of range"}),
    ("raise its own", "GripperStuck: the gripper is stuck",
     {"type": f"{__name__}.GripperStuck", "message": "the gripper is stuck"}),
    ("raise with no message", "RuntimeError", {"type": "RuntimeError", "message": ""}),
    ("stack", "at state, arrays of shapes (3,), (4, 2) cannot be one batch",
     {"type": None, "message": "at state, arrays of shapes (3,), (4, 2) cannot be one batch"}),
], ids=["a built-in", "its own", "with no message", "one of this package's"])
def test_what_a_policy_raised_is_a_500_that_names_its_type_with_its_module(kind, what, said, exception, caplog):
    """A built-in by its name alone; one of this package's own by its message alone, as a robot's code cannot catch it.
    Its traceback is in the server's log, and in the answer from the policy's own frame on - one of this package's own
    has none there."""
    with caplog.at_level("ERROR", logger="sequence_ai.serve"):
        status, refused = _asked(kind, [{"do_user": what, "x_user": 1}])
    assert (status, refused["code"]) == (500, "policy_error")
    got = dict(refused["details"]["exception"])
    tb = got.pop("traceback", None)
    assert refused["detail"] == f"the policy raised {said}" and set(refused["details"]) == {"exception"}
    assert got == exception
    if exception["type"] is None:
        assert tb is None                                    # this package's own: said by its message alone
    else:
        # the policy's frames, down to the line that raised, and none of this package's that served it
        assert tb.startswith("Traceback (most recent call last):") and "in _do" in tb, tb
        assert tb.rstrip().splitlines()[-1].endswith(said) and "/sequence_ai/" not in tb.replace("\\", "/"), tb
    assert [r.exc_info[0].__name__ for r in caplog.records if r.exc_info]     # its traceback: in the log too


def test_a_long_message_is_cut_in_the_answer():
    status, refused = _asked("function", [{"do_user": "raise at length", "x_user": 1}])
    assert status == 500 and len(refused["detail"]) == 1000
    assert len(refused["details"]["exception"]["message"]) == 4000


def test_an_answer_that_cannot_be_sent_is_a_500_with_its_reason():
    status, refused = _asked("function", [{"do_user": "answer what cannot be sent", "x_user": 1}])
    assert (status, refused["code"], refused["details"]) == (500, "policy_error", {"reason": "msgpack"})
    assert refused["detail"].startswith("the policy's answer cannot go back as msgpack: ")


# ── a policy's traceback where a folder of Python's files is reached by a link ─────────────────────────────────────
# the SDK's folder: sequence_ai/, seq/ and tests/
ROOT = Path(__file__).resolve().parents[2]
# serve()'s traceback of a function that raised, and the file sequence_ai was imported from
_SERVED = """
import json
import sequence_ai
from tests.engine.test_serve_refusals import _asked
status, refused = _asked("function", [{"do_user": "raise a built-in", "x_user": 1}])
assert status == 500, refused
print(json.dumps([refused["details"]["exception"]["traceback"], sequence_ai.__file__]))
"""


def _linked(link: Path, folder: "str | Path") -> str:
    """`link`, made a link to `folder` (its own links resolved): the same files by another path."""
    link.symlink_to(os.path.realpath(folder), target_is_directory=True)
    return str(link)


def _named_by(folders: dict) -> str:
    """Code that has sysconfig name the standard library's folders `folders`, before sequence-ai is imported."""
    return ("import sysconfig\n_paths = sysconfig.get_paths\n"
            f"sysconfig.get_paths = lambda *a, **k: {{**_paths(*a, **k), **{folders!r}}}\n")


def _in_its_own_python(tmp_path: Path, code: str, sdk: "str | Path" = ROOT):
    """What `code` prints last, as JSON, run in a Python of its own with the SDK imported from `sdk`."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(sdk), os.environ.get("PYTHONPATH")]))}
    ran = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True,
                         timeout=120)
    assert ran.returncode == 0, ran.stderr[-2000:]
    return json.loads(ran.stdout.strip().splitlines()[-1])


def test_the_standard_librarys_frames_are_hidden_where_python_names_its_folder_by_a_link(tmp_path):
    """Homebrew's Python names its standard library's folder by its opt/ link (sysconfig) and runs its modules from the
    Cellar/ folder the link points to: the thread pool's and asyncio's frames that called the policy are hidden all the
    same, and so are this package's after them."""
    paths = sysconfig.get_paths()
    named = {key: _linked(tmp_path / key, paths[key]) for key in ("stdlib", "platstdlib")}
    tb, _ = _in_its_own_python(tmp_path, _named_by(named) + _SERVED)
    # the policy's frames alone, from its first on
    assert "test_serve_refusals.py" in tb.splitlines()[1] and "/sequence_ai/" not in tb.replace("\\", "/"), tb


def test_a_standard_library_folder_of_links_to_each_of_its_files_holds_its_frames(tmp_path):
    """A standard library's folder that holds a link to each of its files, as conda and stow make one: a thread pool
    run from there is the standard library's by its path as named, and the traceback begins at the policy's frame."""
    stdlib = tmp_path / "stdlib"
    (stdlib / "concurrent" / "futures").mkdir(parents=True)
    pool = stdlib / "concurrent" / "futures" / "thread.py"
    pool.symlink_to(Path(os.path.realpath(sysconfig.get_paths()["stdlib"])) / "concurrent" / "futures" / "thread.py")
    tb = _in_its_own_python(tmp_path, _named_by({"stdlib": str(stdlib), "platstdlib": str(stdlib)}) + f"""
import importlib.util, json
from sequence_ai.engine.data_plane import Refused
from tests.engine.test_serve_refusals import _do
spec = importlib.util.spec_from_file_location("_pool_in_a_folder_of_links", {str(pool)!r})
pool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool)
with pool.ThreadPoolExecutor(max_workers=1) as threads:
    raised = threads.submit(_do, "raise a built-in", 1).exception()
print(json.dumps(Refused.of(raised).details["exception"]["traceback"]))
""")
    assert "test_serve_refusals.py" in tb.splitlines()[1] and "thread.py" not in tb, tb


def test_the_standard_librarys_frames_are_hidden_where_its_modules_are_run_from_a_link_to_its_folder(tmp_path):
    """A thread pool run from a link to the standard library's folder, its frames' file the link's path, is the
    standard library's all the same: the traceback begins at the policy's frame it called."""
    stdlib = _linked(tmp_path / "stdlib", sysconfig.get_paths()["stdlib"])
    spec = importlib.util.spec_from_file_location("_pool_by_a_link",
                                                  os.path.join(stdlib, "concurrent", "futures", "thread.py"))
    pool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pool)
    with pool.ThreadPoolExecutor(max_workers=1) as threads:
        raised = threads.submit(_do, "raise a built-in", 1).exception()
    tb = Refused.of(raised).details["exception"]["traceback"]
    assert tb.splitlines()[1].lstrip().startswith(f'File "{__file__}"') and "thread.py" not in tb, tb


def test_this_packages_frames_are_hidden_where_it_is_imported_through_a_link(tmp_path):
    """sequence-ai imported from a folder by a link to it - macOS's /tmp, a home folder's link to a shared one - runs
    its files by the link's path: its frames are hidden all the same."""
    sdk = _linked(tmp_path / "sdk", ROOT)
    tb, imported = _in_its_own_python(tmp_path, _SERVED, sdk=sdk)
    assert imported.startswith(sdk + os.sep), imported              # run from the link, or this holds nothing
    assert "test_serve_refusals.py" in tb.splitlines()[1] and "/sequence_ai/" not in tb.replace("\\", "/"), tb


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_an_item_that_breaks_its_decoder_is_said_as_the_policys_own_error(kind):
    status, refused = _asked(kind, [FINE, {**FINE, "x_user": BROKEN}])
    message = "frame 1 could not be read: KeyError: 'dtype'"
    assert (status, refused["code"], refused["detail"]) == (
        500, "policy_error", f"the policy raised RuntimeError: {message}")
    assert refused["details"] == {"exception": {"type": "RuntimeError", "message": message}}


def test_an_on_episode_that_raises_as_its_episode_begins_is_said_by_each_act_of_a_class_with_no_observe_function():
    status, refused = _asked("class", [FINE], "begin-fails-1")
    message = "@on_episode raised as the episode began: GripperStuck: no arm is free"
    assert (status, refused["code"]) == (500, "policy_error")
    assert refused["details"] == {"exception": {"type": "RuntimeError", "message": message}}


# ── nothing else of it is affected ─────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bad, status", [({**FINE, "x_user": UNREADABLE}, 400), ({**FINE, "seq.x": 1}, 400),
                                         ({**FINE, "x_user": BROKEN}, 500)],
                         ids=["does not read", "a key of the platform's", "breaks its decoder"])
def test_no_act_after_an_observation_that_did_not_read_is_answered_from_the_one_before_it(kind, bad, status):
    """Every act of that episode says which failed, those after newer observations too, until it ends: one answered
    from the observation before it would move the robot on what it no longer sees."""
    async def go():
        app = _app(kind)
        try:
            await _post(app, "e1", [FINE])
            first = await _act(app, "e1", 1)
            await _post(app, "e1", [bad], first=1)
            second = await _act(app, "e1", 2)
            await _post(app, "e1", [{"do_user": "answer", "x_user": 3}], first=2)
            third = await _act(app, "e1", 3)
            ended = await _request(app, "POST", "/act/episode_end", b'{"episode_id": "e1"}')
            await _post(app, "e1", [{"do_user": "answer", "x_user": 4}])
            return first, second, third, ended[0], await _act(app, "e1", 1)
        finally:
            app.close()

    first, second, third, ended, anew = _run(go())
    assert first == (200, {"x": 1}) and second[0] == third[0] == status
    assert second[1]["detail"] == third[1]["detail"] and "frame 1 " in second[1]["detail"]
    assert ended == 200 and anew == (200, {"x": 4})


@pytest.mark.parametrize("kind", KINDS)
def test_an_act_is_not_answered_from_an_older_observation_once_its_failure_is_let_go_of(kind):
    """As many episodes' failed observations are kept by the copy as latest ones are. One with a key of the platform's
    is refused before its episode is kept, so that many newer failures let go of an older episode's while what it saw
    before was still there: its act is still refused, as it was, never answered from it."""
    async def go():
        app = _app(kind)
        try:
            await _post(app, "older", [FINE, {**FINE, "seq.x": 1}])
            failed = await _act(app, "older", 2)
            for k in range(EPISODES_KEPT):
                await _post(app, f"newer-{k}", [{**FINE, "seq.x": 1}])
                assert (await _act(app, f"newer-{k}", 1))[0] == 400          # it has failed in the copy
            return failed, await _act(app, "older", 2)
        finally:
            app.close()

    failed, after = _run(go())
    assert (failed[0], failed[1]["details"]) == (400, {"reason": "reserved_key"})
    assert after == failed


@pytest.mark.parametrize("expired", [False, True], ids=["its stream kept", "its stream expired"])
@pytest.mark.parametrize("let_go", [False, True], ids=["its failure kept", "its failure let go of"])
@pytest.mark.parametrize("kind", EVERY_KIND)
def test_an_episode_with_a_refused_observation_answers_no_act_until_a_new_one_begins(kind, let_go, expired):
    """Whatever the server still keeps of it: why it failed, gone once EPISODES_KEPT newer episodes failed - from the
    copy, and from the stream's own record, cut here to fewer - and its stream's record, gone once the episode was idle
    for its TTL (StreamStore, 300 s). With neither, its next frame was taken for a whole episode's first, as a robot
    moved from another server sends, and its act was answered - of a policy that keeps state, on state the frames
    between never reached. A new episode is answered as ever."""
    async def go():
        app = _app(kind)
        try:
            store = app._plane.store
            store._failed = FailedEpisodes(kept=8)
            await _post(app, "older", [FINE, {**FINE, "seq.x": 1}])
            assert (await _act(app, "older", 2))[0] == 400
            for k in range(EPISODES_KEPT if let_go else 0):
                await _post(app, f"newer-{k}", [{**FINE, "seq.x": 1}])
                assert (await _act(app, f"newer-{k}", 1))[0] == 400          # it has failed in the copy
            if expired:
                now = store._clock
                store._clock = lambda: now() + store._ttl_s + 1
                store._expire()
                store._clock = now
                assert "older" not in store._eps
            await _post(app, "older", [{"do_user": "answer", "x_user": 7}], first=2)
            after = await _act(app, "older", 3)
            await _post(app, "anew", [{"do_user": "answer", "x_user": 9}])
            return after, await _act(app, "anew", 1)
        finally:
            app.close()

    after, anew = _run(go())
    assert (after[0], after[1]["code"]) == (400, "invalid_request"), after
    if let_go:
        assert "end_episode()" in after[1]["detail"] and after[1]["details"] == {"reason": "observation"}
    assert anew == (200, {"x": 9})


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_an_episode_whose_copy_fails_taking_an_observation_is_lost_not_answered_from_before_it(kind, monkeypatch):
    """Nothing says whether the copy read it: a robot's client starts another episode on 409 episode_lost."""
    async def go():
        app = _app(kind)
        taking = app._plane.copy.observe

        async def breaks(episode, frames, handed):
            if frames[0][0] == 1:
                raise OSError("the copy's pipe broke")
            return await taking(episode, frames, handed)

        monkeypatch.setattr(app._plane.copy, "observe", breaks)
        try:
            await _post(app, "e1", [FINE])
            first = await _act(app, "e1", 1)
            await _post(app, "e1", [{**FINE, "x_user": 2}], first=1)
            second = await _act(app, "e1", 2)
            await _post(app, "e1", [{**FINE, "x_user": 3}], first=2)
            return first, second, await _act(app, "e1", 3)
        finally:
            app.close()

    first, second, third = _run(go())
    assert first == (200, {"x": 1}) and second[0] == 409 and second == third
    assert second[1]["details"] == {"reason": "episode_lost", "episode_id": "e1", "cause": "observation_lost"}
    assert second[1]["detail"] == ("an observation of episode e1 did not reach its policy (OSError: the copy's pipe "
                                   "broke); start a new episode, with a new episode_id")


@pytest.mark.parametrize("kind", EVERY_KIND)
def test_an_episode_whose_post_did_not_read_answers_no_act_until_it_ends(kind):
    """A post the server cannot read is refused to its robot, whose client leaves its observations out and asks for its
    act all the same: refused too, where the post says whose they are."""
    async def go():
        app = _app(kind)
        try:
            await _post(app, "e1", [FINE])
            first = await _act(app, "e1", 1)
            bad = msgpack_io.pack({"episode_id": "e1", "frames": [{"seq": "one", "inputs": FINE}], "skipped": []})
            posted = await _request(app, "POST", "/observe", bad, headers=_OBSERVE)
            out = msgpack_io.pack({"episode_id": "e1", "frames": [], "skipped": [1]})       # as its client goes on
            left_out = await _request(app, "POST", "/observe", out, headers=_OBSERVE)
            second = await _act(app, "e1", 2)
            await _request(app, "POST", "/act/episode_end", b'{"episode_id": "e1"}')
            await _post(app, "e1", [{**FINE, "x_user": 4}])
            return first, posted[0], left_out[0], second, await _act(app, "e1", 1)
        finally:
            app.close()

    first, posted, left_out, second, anew = _run(go())
    assert first == (200, {"x": 1}) and (posted, left_out) == (400, 200)
    assert (second[0], second[1]["details"]) == (400, {"reason": "observation"})
    assert second[1]["detail"].startswith("the observations do not read: ")
    assert anew == (200, {"x": 4})


def test_an_observation_that_fails_is_said_once_in_the_servers_log_with_what_raised_it(caplog):
    """As it fails, and where the policy raised, with where: each act after it says what its robot is told, whatever
    the copy still keeps."""
    async def go():
        app = _app("class that observes")
        try:
            for episode, what in (("e1", "raise its own"), ("e2", "refuse")):
                await _post(app, episode, [FINE, {"do_user": what, "x_user": 1}])
                assert (await _act(app, episode, 2))[0] in (400, 500)
        finally:
            app.close()

    with caplog.at_level("WARNING", logger="sequence_ai.serve"):
        _run(go())
    said = [r for r in caplog.records if "no act of it is answered until it ends" in r.getMessage()]
    assert [(r.levelname, bool(r.exc_info)) for r in said] == [("ERROR", True), ("WARNING", False)]
    assert isinstance(said[0].exc_info[1].__cause__, GripperStuck)
    assert "episode e1: observe raised at frame 1: GripperStuck: the gripper is stuck" in said[0].getMessage()


class _Batched:
    """A @seq.concurrent class that takes its acts as a list, and keeps its first call until it is let out."""

    out = threading.Event()
    calls: list = []

    def act(self, obs):
        type(self).calls.append(len(obs))
        if obs[0]["do_user"] == "hold":
            assert type(self).out.wait(10)
        return [_do(o["do_user"], o["x_user"]) for o in obs]


_Batched.act.__seq_concurrent__ = {"sizes": [1, 2, 3, 4], "collate": False}


@pytest.mark.parametrize("bad, status, details", [
    ({"do_user": "refuse", "x_user": 5}, 400, {"reason": "observation"}),
    ({"do_user": "raise its own", "x_user": 5}, 500, {"exception": {"type": f"{__name__}.GripperStuck",
                                                                    "message": "the gripper is stuck"}}),
    ({**FINE, "seq.x": 1}, 400, {"reason": "reserved_key"}),
    ({**FINE, "x_user": UNREADABLE}, 400, {"reason": "observation"}),
], ids=["refused", "raised on", "a key of the platform's", "does not read"])
def test_in_a_batch_only_the_act_that_fails_fails_each_with_its_own_answer(bad, status, details):
    _Batched.out.clear()
    _Batched.calls.clear()
    copy = _copy(_Batched, {SeqFlags.INFER: "act"})
    frames = {"held": {"do_user": "hold", "x_user": 0}, "a": {**FINE, "x_user": 2}, "bad": bad,
              "c": {**FINE, "x_user": 3}}

    async def go():
        app = App(copy.call, copy=copy, batch=copy.batch)
        try:
            for episode, frame in frames.items():
                await _post(app, episode, [frame])
            held = asyncio.ensure_future(_act(app, "held", 1))
            while not _Batched.calls:
                await asyncio.sleep(0.01)
            rest = [asyncio.ensure_future(_act(app, episode, 1)) for episode in ("a", "bad", "c")]
            await asyncio.sleep(0.2)                     # they wait for the model, together
            _Batched.out.set()
            return await held, *[await act for act in rest]
        finally:
            _Batched.out.set()
            app.close()

    held, a, refused, c = _run(go())
    assert (held, a, c) == ((200, {"x": 0}), (200, {"x": 2}), (200, {"x": 3}))
    said = dict(refused[1]["details"])
    if "exception" in said:
        # the act that raised carries the policy's traceback beside its type and message, its last line what it raised
        exception = dict(said["exception"])
        assert exception.pop("traceback").rstrip().endswith("GripperStuck: the gripper is stuck")
        said["exception"] = exception
    assert (refused[0], said) == (status, details)
