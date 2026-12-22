"""
A name the platform sent - a file of a listing, a member of a download - as a path under the folder it is written into,
never outside it.

In one sentence: the name's parts as every file the package writes is checked (parts_of, from
sequence_ai._core.file_names: split at "/" and at "\\", a separator to Windows) → refused when the name is empty or
absolute, or a part steps up (".."), names a drive ("C:") or holds a control character → else the folder joined with
them.

WHY on the user's machine as well as on the platform: the platform refuses such names where they enter it, and what a
download names is written on the user's machine, which must not need that to hold.
"""
from __future__ import annotations

import pathlib


from sequence_ai._core.file_names import parts_of


def under(folder: str | pathlib.Path, name: object) -> pathlib.Path:
    """`name`, a relative path the platform sent, under `folder`; InvalidRequest for one that is not."""
    parts = parts_of(name)
    if parts is None:
        from sequence_ai.errors import InvalidRequest

        raise InvalidRequest(f"the platform named a file {str(name)[:200]!r}, which would be written outside {folder}: "
                             "nothing was written")
    return pathlib.Path(folder).joinpath(*parts)
