"""
PyAV's libraries checked by macOS before a first video frame needs them: a robot's, from its program's first connect()
(sequence_ai/__init__.py), and a server's of your own, once it is ready (engine/serve.py).

In one sentence: ahead() → on a Mac where PyAV is installed, one more Python loads it and this package's codec beside
this program, once, and is over with it → the first frame that this program encodes or decodes finds each library
checked and each module compiled.

WHY: the first process to load PyAV after it is installed waits while macOS checks its libraries, one after another,
2 to 20 s in all, and every process after it loads them at once: a robot's first sequence_ai.Video frame waited so, its
policy long ready. The codec's own first load compiles pydantic, half a second more.
WHY for every program, one that sends no video too: until a robot's first frame nothing says how it will send it, and
what it costs a program that needs none is a quarter of a second of another process's time, and 50 MB for as long.
WHY a process of its own: a library is loaded holding the interpreter's lock, so a thread of this program would hold up
the robot's loop, library after library. macOS remembers what it checked, whichever process asked.
"""
from __future__ import annotations

import importlib.metadata
import os
import subprocess
import sys
import threading





_LOAD = """
import os, sys, threading
os.closerange(3, 1024)
threading.Thread(target=lambda: os.read(0, 1) or os._exit(0), daemon=True).start()
sys.path += sys.argv[1:]
import av, sequence_ai.base.codec.marked
"""
_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_begun = threading.Lock()


def ahead() -> None:
    """Begun beside this program, which goes on at once; once a process, whichever of its threads connects first.
    Nothing where this program is no Python to start again: packed into one file, or run inside another program, its
    sys.executable opens that program."""
    a_python = os.path.basename(sys.executable or "").lower().startswith("python") and not getattr(sys, "frozen", False)
    if sys.platform == "darwin" and a_python and "av" not in sys.modules and _begun.acquire(blocking=False):
        threading.Thread(target=_load, daemon=True, name="seq-video-check").start()


def _load() -> None:
    try:


        folders = [str(importlib.metadata.distribution(name).locate_file("")) for name in ("av", "pydantic")]

        python = subprocess.Popen([sys.executable, "-I", "-S", "-c", _LOAD, *folders, _HERE], stdin=subprocess.PIPE,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=False)
    except (importlib.metadata.PackageNotFoundError, OSError):
        return
    python.wait()
    python.stdin.close()
