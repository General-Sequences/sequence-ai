# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""What a run reads in a process of its own: it comes as it was made there, what goes wrong there is raised here, and
that process is over when the run is."""
import itertools
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sequence_ai.base")         # the datasets it reads need the contract

from sequence_ai.engine import apart, lerobot  # noqa: E402
from sequence_ai.errors import InvalidRequest  # noqa: E402

linux = pytest.mark.skipif(sys.platform != "linux", reason="a run on an NVIDIA GPU reads so, which a Mac has not")


def over(pid, seconds=20):
    """Waits until there is no process `pid`, or none that runs."""
    until, stat = time.monotonic() + seconds, Path(f"/proc/{pid}/stat")
    while time.monotonic() < until:
        try:
            if stat.read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except OSError:
            return True
        time.sleep(0.01)
    return False


@linux
@pytest.mark.parametrize("how", ["read there", "refused", "no such call"])      # the other two are written to it
def test_a_tensor_of_any_kind_comes_as_it_was_made(monkeypatch, how):
    readv, read = apart._readv(), []
    monkeypatch.setattr(apart, "_SPAN", 1_000_003)                              # its bytes in several, the last a short
    monkeypatch.setattr(apart, "_readv", {
        "read there": lambda: lambda *what: read.append(readv(*what)) or read[-1],
        "refused": lambda: lambda *what: -1, "no such call": lambda: None}[how])
    pictures = torch.randint(255, (8, 3, 480, 640), dtype=torch.uint8)          # more than a socket holds
    made = [pictures, pictures[:, :, ::3].permute(0, 2, 3, 1), torch.tensor(2.5), torch.empty(0, 4), torch.ones(3) > 2,
            torch.randn(5, dtype=torch.float64), torch.randn(7).to(torch.bfloat16), torch.arange(5, dtype=torch.int16)]
    batch, = apart.read({"tensors": made, "words": ("a", None, 1.5), "by": os.getpid()} for _ in range(1))
    assert batch["words"] == ("a", None, 1.5) and len(batch["tensors"]) == len(made) and batch["by"] != os.getpid()
    for there, here in zip(made, batch["tensors"]):
        assert there.dtype == here.dtype and there.shape == here.shape and torch.equal(there, here)
        here.add_(1) if here.dtype != torch.bool else here.logical_not_()       # its own, that no other is read into
    assert sum(read) == (sum(t.numel() * t.element_size() for t in made) if how == "read there" else 0)


@linux
def test_what_goes_wrong_there_is_raised_here_as_it_was():
    class Two(Exception):
        def __init__(self, a, b):
            super().__init__(f"{a} and {b}")

    def cut_short(why):
        yield 1
        raise why

    def raised(why, by, match):
        its = apart.read(cut_short(why))
        assert next(its) == 1
        with pytest.raises(by, match=match) as raised:
            next(its)
        assert "in cut_short" in str(raised.value.__cause__)
        return raised.value

    assert raised(InvalidRequest("a video cut short", hint="film it again"), InvalidRequest, "cut short").hint == \
        "film it again"
    raised(EOFError("no more of a file"), EOFError, "no more of a file")        # neither is of what they are told by
    raised(ConnectionResetError("where a file is"), ConnectionResetError, "where a file is")
    raised(Two("this", "that"), RuntimeError, "Two: this and that")             # which cannot be made again
    its = apart.read([1, lambda: None])
    assert next(its) == 1
    with pytest.raises(Exception, match="lambda"):                              # nor this written down
        next(its)


@linux
@pytest.mark.parametrize("by, raised, match", [
    (signal.SIGKILL, InvalidRequest, "was killed, as where a machine has no more memory: lower batch_size in @loss"),
    (signal.SIGALRM, RuntimeError, r"was ended by signal \d+ \(Alarm clock\)$")], ids=["killed", "ended"])
def test_a_run_whose_reading_is_ended_says_by_what(by, raised, match):
    its = apart.read(os.getpid() if n == 0 else time.sleep(60) for n in itertools.count())
    os.kill(next(its), by)
    with pytest.raises(raised, match=match):
        next(its)


@linux
def test_a_run_whose_reading_another_waited_for_says_it_is_over():
    its = apart.read(os.getpid() if n == 0 else os._exit(3) for n in itertools.count())
    os.waitpid(next(its), 0)
    with pytest.raises(RuntimeError, match="the process that reads the dataset ended by itself$"):
        next(its)


def raises():
    raise RuntimeError("Cannot re-initialize CUDA in forked subprocess")


@linux
@pytest.mark.parametrize("does", [raises, lambda: time.sleep(60), lambda: os._exit(3), lambda: lambda: None],
                         ids=["raises", "waits for ever", "ends", "cannot be written down"])
def test_where_no_first_batch_comes_from_there_all_are_read_here(monkeypatch, does):
    run, fork, pids = os.getpid(), os.fork, []
    monkeypatch.setattr(os, "fork", lambda: pids.append(fork()) or pids[-1])
    monkeypatch.setattr(apart, "_SILENT", 1)

    def reads():
        for n in range(3):
            yield n, os.getpid() == run or does()

    assert list(apart.read(reads())) == [(n, True) for n in range(3)]
    with pytest.raises(ChildProcessError):                                      # nor is that process left
        os.waitpid(*pids, os.WNOHANG)


@linux
def test_a_batch_after_the_first_is_waited_for_as_long_as_it_takes(monkeypatch):
    monkeypatch.setattr(apart, "_SILENT", 1)
    pids = list(apart.read(time.sleep(1.5 * n) or os.getpid() for n in range(2)))
    assert len(pids) == 2 and len(set(pids)) == 1 and os.getpid() not in pids


@linux
def test_a_reading_that_is_killed_while_a_batch_is_copied_says_so(monkeypatch):
    monkeypatch.setattr(apart, "_readv", lambda: lambda pid, *what: os.kill(pid, signal.SIGKILL) or -1)
    with pytest.raises(InvalidRequest, match="was killed"):
        next(apart.read([torch.ones(3)]))


@linux
def test_a_reading_that_is_killed_as_it_begins_is_not_begun_here():
    run = os.getpid()
    with pytest.raises(InvalidRequest, match="was killed"):                     # where it would end the run too
        next(apart.read("here" if os.getpid() == run else os.kill(os.getpid(), signal.SIGKILL) for _ in range(3)))


@linux
def test_all_that_is_printed_there_is_said_and_once():
    said = subprocess.run([sys.executable, "-c", (
        "from sequence_ai.engine import apart\n"
        "def reads():\n"
        "    for n in range(4000):\n"
        "        print('read', n)\n"
        "        yield n\n"
        "print('begun')\n"
        "for n in apart.read(reads()):\n"
        "    if n == 3000: break\n"
        "print('done')")], stdout=subprocess.PIPE, text=True, timeout=120)
    lines = said.stdout.splitlines()
    read = [line for line in lines if line.startswith("read")]
    assert lines[0] == "begun" and lines.count("begun") == lines.count("done") == 1 and len(read) > 3000
    assert read == [f"read {n}" for n in range(len(read))]


@linux
def test_what_the_run_is_told_does_not_end_its_reading():
    its = apart.read(time.sleep(n and 0.5) or os.getpid() for n in range(4))
    pid = next(its)                                                             # which reads the next while it is told
    for told in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2):
        os.kill(pid, told)
    assert list(its) == [pid] * 3 and pid != os.getpid()


@linux
def test_no_process_is_left():
    done, left = apart.read(os.getpid() for _ in range(2)), apart.read(os.getpid() for _ in itertools.count())
    pids = [list(done)[0], next(left)]
    left.close()
    for pid in pids:
        with pytest.raises(ChildProcessError):                                  # waited for, and no zombie
            os.waitpid(pid, os.WNOHANG)
    killed = subprocess.run([sys.executable, "-c", (
        "import itertools, os; from sequence_ai.engine import apart\n"
        "its = apart.read(os.getpid() for _ in itertools.count())\n"
        "print(next(its), flush=True); os.kill(os.getpid(), 9)")], stdout=subprocess.PIPE, timeout=120)
    assert killed.returncode == -signal.SIGKILL and over(int(killed.stdout))


@linux
def test_the_pictures_a_run_keeps_are_kept_where_it_reads():
    shown = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)

    def reads():
        files = lerobot._files()
        files.kept.keep(("a dataset", "a camera", 0), shown)
        yield files is ours, files.kept.room, files.kept.get(("a dataset", "a camera", 0)).tolist()

    with lerobot._keeping(1 << 20):
        ours = lerobot._files()
        assert list(apart.read(reads())) == [(False, (1 << 20) - shown.nbytes, shown.tolist())]
        assert not ours.kept.held


@pytest.mark.parametrize("no", ["process", "socket", "fork"])
def test_where_no_process_can_be_forked_it_is_read_here(monkeypatch, no):
    def refused():
        raise OSError("Cannot allocate memory")

    if no != "process":
        monkeypatch.setattr(apart.socket, "socketpair", refused)
    monkeypatch.setattr(os, "fork", refused)
    if no == "fork":                                                            # as Windows, which needs no socket then
        monkeypatch.delattr(os, "fork")
    batch, = apart.read([{"state": torch.arange(3), "pid": os.getpid()}])
    assert batch["pid"] == os.getpid() and torch.equal(batch["state"], torch.arange(3))
