# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
What a run reads ahead, read in a process of its own.

In one sentence: a process forked from the run goes through the same iterable -> says each batch down a socket, but not
its tensors' bytes -> which the run copies out of that process's memory into memory that a GPU copies from by itself.

WHY not by threads of the run's own: Python runs one thread at a time. A step hands the GPU its work in thousands of
small calls, and between any two of them a thread that reads pictures may take the turn, which the GPU then waits for.

WHY forked: it begins with all that the run has made ready to read by, and none of that has to be written down. What a
process that uses a GPU leaves its child is one the child cannot use: what is read here is on the CPU.
"""
from __future__ import annotations

import contextlib
import ctypes
import functools
import gc
import io
import itertools
import os
import pickle
import signal
import socket
import struct
import sys
import traceback
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from ..errors import InvalidRequest

__all__ = ["each_tensor", "read"]

_SILENT = 60                            # the seconds after which a first batch is not waited for any more
_SIZES = struct.Struct("<QQQ")          # before each batch: how many bytes are said of it, its tensors, their bytes
_WHERE = struct.Struct("<QQQ")          # and of each tensor: where its bytes go among theirs, where they are, how many
_ALIGNED = 64                           # where a tensor's bytes may begin, whatever its numbers are
_HAS, _ASKS = b"1", b"0"                # what the run answers: it has those bytes, or they are to be written too
_SPAN, _THREADS = 8 << 20, 4            # the bytes a thread copies at a time, and how many do: one alone takes longer


class _Raised:
    """What ended the reading, and where that was: a traceback cannot leave its process, but in words."""

    def __init__(self, exc: BaseException) -> None:
        self.where = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        try:
            self.exc = pickle.loads(pickle.dumps(exc))      # one may not be made again of what it holds
        except Exception:
            self.exc = RuntimeError(f"{type(exc).__name__}: {exc}")


class _There(Exception):
    """Those words, as the cause of what is raised here again."""

    def __str__(self) -> str:
        return f"\n{self.args[0]}"


class _Over(Exception):
    """The process that reads is gone."""


class _Here(Exception):
    """No first batch comes from there: all of them can still be made here."""


class _Says(pickle.Pickler):
    """A value but for its tensors' numbers, which `held` has: each tensor's bytes, that begin where the last's end."""

    def __init__(self, value: Any) -> None:
        self.held, self.size, self.words = [], 0, io.BytesIO()
        super().__init__(self.words, pickle.HIGHEST_PROTOCOL)
        self.dump(value)

    def persistent_id(self, value: Any) -> Optional[tuple]:
        import torch

        if not isinstance(value, torch.Tensor):
            return None
        at, flat = self.size, value.contiguous().reshape(-1).view(torch.uint8)
        self.held.append(flat)
        self.size += len(flat) + -len(flat) % _ALIGNED
        return at, len(flat), value.dtype, tuple(value.shape)

    def to(self, other: socket.socket) -> None:
        words, at, where = self.words.getbuffer(), 0, b""
        for flat in self.held:
            where += _WHERE.pack(at, flat.data_ptr(), len(flat))
            at += len(flat) + -len(flat) % _ALIGNED
        other.sendall(_SIZES.pack(len(words), len(self.held), self.size) + words + where)
        if not self.size or other.recv(1) == _HAS:
            return
        for flat in self.held:
            other.sendall(flat.numpy())
            other.sendall(bytes(-len(flat) % _ALIGNED))


class _Hears(pickle.Unpickler):
    """A value as _Says said it, its tensors' numbers in `whole`."""

    def __init__(self, words: Any, whole: Any) -> None:
        super().__init__(io.BytesIO(words))
        self.whole = whole

    def persistent_load(self, told: tuple) -> Any:
        at, size, dtype, shape = told
        return self.whole[at: at + size].view(dtype).reshape(shape)


def read(batches: Iterable) -> Iterator:
    """Each of `batches`, its tensors in memory that a GPU copies from by itself: made by a process that is forked as
    the first is asked for, and what is raised there is raised here. That process is over once this iterator is closed,
    or this process ends, however it does: nobody hears it any more.

    They are made here where no process can be forked, and where no first batch comes from one: what an arm computes on
    a GPU, or by threads that a library began before, a fork cannot."""
    with contextlib.suppress(_Here):
        return (yield from _made_apart(batches))
    for batch in batches:
        yield each_tensor(batch, _pinned)


def _made_apart(batches: Iterable) -> Iterator:
    """read(), all by a process of its own, or _Here."""
    with contextlib.suppress(AttributeError, ValueError, OSError):
        sys.stdout.flush()                                  # what waits in it would be written by both
    ends: tuple = ()
    try:
        fork = os.fork                      # which Windows has not
        ours, theirs = ends = socket.socketpair()
        pid = fork()
    except (AttributeError, OSError):       # and a system that promises no memory twice allows none
        for end in ends:
            end.close()
        raise _Here from None
    if not pid:
        try:
            ours.close()
            _tell(batches, theirs)
        except (BrokenPipeError, ConnectionResetError):     # nobody hears it
            pass
        except BaseException:
            traceback.print_exc()
        finally:
            os._exit(1)                                     # and does nothing that the run would do as it exits
    theirs.close()
    lives, begun, copies = True, False, ThreadPoolExecutor(_THREADS, "copies")
    try:
        ours.settimeout(_SILENT)
        while (batch := _heard(ours, functools.partial(_copied, copies, pid))) is not None:
            if isinstance(batch, _Raised):
                raise batch.exc from _There(batch.where)
            ours.settimeout(None)
            begun = True
            yield batch
    except _Over:
        lives, gone = False, _gone(pid)
        raise gone if begun or isinstance(gone, InvalidRequest) else _Here from None
    except Exception:
        if begun:
            raise
        raise _Here from None                               # which raises it again, but for what was the fork's alone
    finally:
        if lives:
            with contextlib.suppress(ProcessLookupError, ChildProcessError):    # another may wait for every child
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
        ours.close()
        copies.shutdown(wait=False)


def _gone(pid: int) -> Exception:
    """What to say of the process `pid`, which read and is no more."""
    how = 0
    with contextlib.suppress(ChildProcessError):            # another waited for it, and knows
        how = os.waitpid(pid, 0)[1]
    by = os.WTERMSIG(how) if os.WIFSIGNALED(how) else None
    if by == signal.SIGKILL:
        return InvalidRequest("the process that reads the dataset was killed, as where a machine has no more memory: "
                              "lower batch_size in @loss, or train on a machine with more memory")
    return RuntimeError("the process that reads the dataset "
                        + ("ended by itself" if by is None else f"was ended by signal {by} ({signal.strsignal(by)})"))


def _tell(batches: Iterable, to: socket.socket) -> None:
    """Every one of `batches` written to `to`, and what ended them: None, or _Raised."""
    import torch

    for one in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1, signal.SIGUSR2):     # the run's, which says what follows
        signal.signal(one, signal.SIG_IGN)
    with contextlib.suppress(AttributeError, ValueError, OSError):
        sys.stdout.reconfigure(line_buffering=True)         # it is killed in the end, with whatever waits in that
    gc.freeze()                                             # to look through the run's own things copies them all
    torch.set_num_threads(1)                                # the threads torch had are the run's, and none came along
    each, goes_on = iter(batches), True
    while goes_on:
        try:
            said = _Says(batch := next(each, None))
            goes_on = batch is not None
        except BaseException as exc:
            said, goes_on = _Says(_Raised(exc)), False
        said.to(to)


def _heard(of: socket.socket, copied: Callable[[list, int], bool]) -> Any:
    import torch

    try:
        size, count, tensors = _SIZES.unpack(_filled(of, bytearray(_SIZES.size)))
        words, where = _filled(of, bytearray(size)), _filled(of, bytearray(count * _WHERE.size))
        whole = torch.empty(tensors, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
        if tensors:
            has = copied(list(_WHERE.iter_unpack(where)), whole.data_ptr())
            of.sendall(_HAS if has else _ASKS)
            if not has:
                _filled(of, whole.numpy())
    except (BrokenPipeError, ConnectionResetError):
        raise _Over from None
    return _Hears(words, whole).load()


def _copied(threads: ThreadPoolExecutor, pid: int, where: list, into: int) -> bool:
    """Whether the bytes that `where` (_WHERE's) says of the process `pid` are at the address `into` now: a system may
    let no process read another's memory, not even its child's."""
    if (readv := _readv()) is None:
        return False
    spans = [(into + at + n, there + n, min(_SPAN, size - n))
             for at, there, size in where for n in range(0, size, _SPAN)]

    def one(k: int) -> bool:
        ours, theirs, sizes = zip(*spans[k::_THREADS])
        each = ctypes.c_size_t * (2 * len(sizes))           # an address and a size, and so on
        return readv(pid, each(*itertools.chain(*zip(ours, sizes))), len(sizes),
                     each(*itertools.chain(*zip(theirs, sizes))), len(sizes), 0) == sum(sizes)

    # all of them are over before any other byte is written there, or that process is told that it may go on
    return all([*threads.map(one, range(min(_THREADS, len(spans))))])


@functools.lru_cache(maxsize=None)
def _readv() -> Optional[Callable]:
    readv = getattr(ctypes.CDLL(None), "process_vm_readv", None)
    if readv is not None:
        readv.restype, readv.argtypes = ctypes.c_ssize_t, [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong]
    return readv


def _filled(of: socket.socket, into: Any) -> Any:
    left = memoryview(into)
    while left:
        got = of.recv_into(left, 0, socket.MSG_WAITALL)
        if not got:
            raise _Over
        left = left[got:]
    return into


def _pinned(tensor: Any) -> Any:
    import torch

    return tensor.pin_memory() if torch.cuda.is_available() else tensor


def each_tensor(value: Any, do: Callable[[Any], Any]) -> Any:
    """`value` with what `do` returns of each tensor in it, at any depth of its dicts and lists, in its place."""
    import torch

    if isinstance(value, torch.Tensor):
        return do(value)
    if isinstance(value, dict):
        return {k: each_tensor(v, do) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        each = [each_tensor(v, do) for v in value]
        return type(value)(*each) if hasattr(value, "_fields") else type(value)(each)
    return value
