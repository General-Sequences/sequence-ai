# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""What a command says to type, typed: a dataset's cameras, its columns and its arm are named by whoever recorded it."""
import subprocess

NAMES = ["a'$(touch ran)'b", 'a"b$(touch ran)', "a\n$(touch ran)\nb; touch ran"]


def as_read(words, folder):
    """The arguments that a program is handed of `words`, pasted into a shell, which does nothing else."""
    (there := folder / "pasted").mkdir()
    ran = subprocess.run(["sh", "-c", f"printf '%s\\0' {words}"], cwd=there, capture_output=True, text=True)
    assert not list(there.iterdir()), f"it ran what is in a name: {words}"
    assert ran.returncode == 0, ran.stderr
    return ran.stdout.split("\0")[:-1]
