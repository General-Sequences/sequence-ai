

"""
A Hugging Face repo as a folder of this machine: a dataset `sequence train` reads, or weights a policy's class names.

    hub.folder("hf://org/name@v2", dataset=True)            # downloaded once, kept where huggingface_hub keeps it
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from seq.errors import PolicyDefinitionError

__all__ = ["folder"]

_LOGIN = "`hf auth login`, or HF_TOKEN set to a token"


def folder(uri: str, *, dataset: bool = False, instead: str = "name its folder",
           say: Callable[[str], Any] = print) -> str:
    """The files of the repo `uri` names - hf://org/name, or hf://org/name@revision - downloaded where they are not here
    yet: their folder. PolicyDefinitionError, in one line, for one that cannot be had. `instead`: what to do with a repo
    downloaded by hand."""
    repo, _, revision = uri[len("hf://"):].strip("/").partition("@")
    if dataset:
        repo = repo.removeprefix("datasets/")
        if len(list(filter(None, repo.split("/")))) != 2:
            raise PolicyDefinitionError(f"{uri} names no dataset: write hf://org/name, or hf://org/name@revision")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        needs = "'sequence-ai[data]'" if dataset else "huggingface_hub"
        raise PolicyDefinitionError(f"{uri} is on Hugging Face: pip install {needs}, or download it and "
                                    f"{instead}") from None
    say(f"downloading {repo}{'@' + revision if revision else ''} from Hugging Face")
    try:
        return snapshot_download(repo, repo_type="dataset" if dataset else "model", revision=revision or None)
    except Exception as exc:
        why = _why(exc, "dataset" if dataset else "model", revision)
        raise PolicyDefinitionError(f"{uri} was not downloaded: {why}") from exc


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
