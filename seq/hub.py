

"""
A Hugging Face repo as a folder of this machine: a dataset `sequence train` reads, or weights a policy's class names -
a whole repo, or one file or folder of it, which is then all that is downloaded.

    hub.folder("hf://org/name@v2", dataset=True)            # downloaded once, kept where huggingface_hub keeps it
    hub.folder("hf://org/name@v2/checkpoints/last.pt")      # a folder of that file alone
"""
from __future__ import annotations

import functools
import glob
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from seq.errors import PolicyDefinitionError
from sequence_ai._core.daemons import Daemons, finished

__all__ = ["LeftDownloading", "files", "folder"]

_LOGIN = "`hf auth login`, or HF_TOKEN set to a token"


_WEIGHTS = re.compile(r"hf://([^/@]+(?:/[^/@]+)?)(?:@(refs/(?:pr|convert)/[^/]+|[^/]*))?/*(.*?)/*")


class LeftDownloading(KeyboardInterrupt):
    """A Ctrl-C while huggingface_hub downloads. Its threads go on with the files they have, and Python waits for them as
    it ends, minutes of a model's: the program ends without that (os._exit)."""


def files(uri: str) -> list[str] | None:
    """The files of a model's repo that `uri` names, hf://org/name@revision/path, by their paths from there on, before any
    is downloaded; None where Hugging Face does not say: away, or no such repo, which its download says."""
    repo, revision, path = _model(uri)
    from huggingface_hub import HfApi

    try:
        held = HfApi().list_repo_files(repo, revision=revision or None)
    except Exception:
        return None
    return [file.removeprefix(f"{path}/") for file in held if not path or file.startswith(f"{path}/")]


def _model(uri: str) -> tuple[str, str, str]:
    """(the repo, its revision, the path in it) that a model's `uri` names, "" for what it leaves out."""
    named = _WEIGHTS.fullmatch(uri)
    if named is None:
        raise PolicyDefinitionError(f"{uri} names no model: write hf://org/name, hf://org/name@revision, or a file "
                                    "or a folder of it, hf://org/name@revision/path")
    return tuple(part or "" for part in named.groups())


def folder(uri: str, *, dataset: bool = False, into: str | os.PathLike | None = None,
           instead: str = "name its folder", say: Callable[[str], Any] = print, only: tuple[str, ...] = ()) -> str:
    """The files of the repo `uri` names - hf://org/name, or hf://org/name@revision; of a model's, one folder or file of
    it too, hf://org/name@revision/path - downloaded where they are not here yet: their folder, laid out as the platform
    hands a deployed class its weights. PolicyDefinitionError, in one line, for one that cannot be had. `into`: a folder
    of its own to download into, laid out as the repo is, the one with what `uri` names in it given back. `instead`:
    what to do with a repo downloaded by hand. `only`: the files of a whole repo that are wanted, as patterns: "meta/*"."""
    if dataset:
        repo, _, revision = uri[len("hf://"):].strip("/").partition("@")
        repo, path = repo.removeprefix("datasets/"), ""
        if len(list(filter(None, repo.split("/")))) != 2:
            raise PolicyDefinitionError(f"{uri} names no dataset: write hf://org/name, or hf://org/name@revision")
    else:
        repo, revision, path = _model(uri)
    try:
        from huggingface_hub import snapshot_download, utils
    except ImportError:
        needs = "'sequence-ai[data]'" if dataset else "huggingface_hub"
        raise PolicyDefinitionError(f"{uri} is on Hugging Face: pip install {needs}, or download it and "
                                    f"{instead}") from None
    say(f"downloading {repo}{'@' + revision if revision else ''}{'/' + path if path else ''} from Hugging Face")

    def got(revision: str, path: str) -> Path:
        part = glob.escape(path)
        download = functools.partial(
            snapshot_download, repo, repo_type="dataset" if dataset else "model", revision=revision or None,
            allow_patterns=[part, f"{part}/*"] if path else list(only) or None, local_dir=into)
        try:
            whole = Daemons(1, "seq-hub").submit(download)
            finished([whole])
            return Path(whole.result())
        except KeyboardInterrupt:
            for half in _halves():
                half.unlink(missing_ok=True)
            raise LeftDownloading from None

    try:
        try:
            whole = got(revision, path)
        except (utils.RevisionNotFoundError, utils.LocalEntryNotFoundError, IsADirectoryError) as first:
            if not (revision and path):
                raise
            try:
                whole, path = got(f"{revision}/{path}", ""), ""
            except (utils.RevisionNotFoundError, utils.LocalEntryNotFoundError) as second:

                raise second if isinstance(first, IsADirectoryError) else first
        there = whole / path
        if there.is_file():
            return _alone(there, whole.name) if into is None else str(there.parent)
    except Exception as exc:
        why = _why(exc, "dataset" if dataset else "model", revision)
        raise PolicyDefinitionError(f"{uri} was not downloaded: {why}") from exc
    if not there.is_dir():
        raise PolicyDefinitionError(f"{uri} was not downloaded: it has no file or folder {path} at "
                                    f"{revision or 'main'}")
    return str(there)


def _halves() -> list[Path]:
    """What huggingface_hub has of each file on its way in this process, where it is named for this download alone: no
    later one goes on from it, and huggingface_hub, which takes it away as its download fails, is not waited for."""
    try:
        import fcntl

        held = [int(fd) for fd in os.listdir("/dev/fd")]
    except (ImportError, OSError):
        return []
    halves = []
    for fd in held:
        try:
            at = (os.fsdecode(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).rstrip(b"\0"))
                  if hasattr(fcntl, "F_GETPATH") else os.readlink(f"/dev/fd/{fd}"))
        except OSError:
            continue
        if re.search(r"\.[0-9a-f]{8}\.incomplete$", at):
            halves.append(Path(at))
    return halves


def _alone(file: Path, commit: str) -> str:
    """A folder of `file` and nothing else: where huggingface_hub keeps it, whatever else of its repo was ever
    downloaded is beside it, and a policy may take the one file its folder has. It is in snapshots/<commit> as there,
    which is where serve_local._commit reads what is served."""
    folder = Path(tempfile.mkdtemp(prefix="sequence-weights-"), "snapshots", commit)
    folder.mkdir(parents=True)
    (folder / file.name).symlink_to(file)
    return str(folder)


def _why(exc: Exception, what: str, revision: str) -> str:
    from huggingface_hub import utils

    if isinstance(exc, utils.GatedRepoError):
        return f"its owner lets in who accepts its terms, on its page there: accept them, and log in with {_LOGIN}"
    if isinstance(exc, utils.RepositoryNotFoundError):
        return f"there is no {what} of that name, or it is a private one, which takes a login: {_LOGIN}"
    if isinstance(exc, utils.RevisionNotFoundError):
        return f"it has no revision {revision}"
    first = f"{type(exc).__name__}: {exc}".strip().splitlines()[0]
    if isinstance(exc, utils.LocalEntryNotFoundError):
        cause = exc.__cause__
        first = "Hugging Face did not answer, and it is not on this machine from before" + (
            f" ({str(cause).strip().splitlines()[0]})" if cause is not None and str(cause).strip() else "")
    return first
