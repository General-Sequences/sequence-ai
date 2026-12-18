"""
`sequence skill`: the skill a coding assistant deploys a robot policy by, written where the assistants look for one.

In one sentence: this release's own copy of the skill, SKILL.md and the references it names - skills/sequence in the
repository, seq/_skill in the wheel - → a copy in <here>/.claude/skills/sequence and another in
<here>/.agents/skills/sequence, or in the home folder's two with --global → the line to ask an assistant with.

WHY these two folders: Claude Code reads a project's .claude/skills alone, and Codex, Cursor, Gemini CLI and GitHub
Copilot each read .agents/skills.


WHY out of the release and never downloaded: what it teaches is this release's commands; a newer page's are refused here.
WHY a copy in each and no link from one to the other: a link needs a privilege on Windows, and `git clone` on it writes
the link's text. WHY a person's Python and not npx: what installs sequence-ai runs this; npx skills wants Node 22.

"""
from __future__ import annotations

import os
from pathlib import Path

from seq.errors import SeqAuthoringError



NAME = "sequence"

FOLDERS = (".claude", ".agents")

_OURS = "General Sequences"


def shipped() -> Path:
    """The skill's folder in this install: seq/_skill, where the wheel carries it (pyproject.toml's force-include) -
    or, run from a checkout, whose seq/ has none, the repository's own skills/sequence."""
    here = Path(__file__).resolve().parent
    packed = here / "_skill"
    return packed if packed.is_dir() else here.parent / "skills" / NAME


def files(skill: Path | None = None) -> list[str]:
    """The skill's files, each its path in the skill's folder: SKILL.md and its references, nothing else of the folder
    (a Finder's .DS_Store)."""
    top = skill or shipped()
    return sorted(p.relative_to(top).as_posix() for p in top.rglob("*.md"))


def places(everywhere: bool, here: Path | None = None) -> list[Path]:
    """The folders the skill is written to: this folder's .claude and .agents, or with `everywhere` the home folder's -
    Claude Code's where CLAUDE_CONFIG_DIR says, as it reads it itself."""
    if not everywhere:
        return [(here or Path(".")) / folder / "skills" / NAME for folder in FOLDERS]
    home = Path.home()
    claude = Path(os.environ.get("CLAUDE_CONFIG_DIR") or home / FOLDERS[0])
    return [claude / "skills" / NAME, home / FOLDERS[1] / "skills" / NAME]


def _refuse_others(dest: Path) -> None:
    """A skill of somebody else's that holds the name, refused rather than written over: its SKILL.md never says whose
    ours is (_OURS). One of ours, an earlier release's or edited since, is brought up to date."""
    try:
        text = (dest / "SKILL.md").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    if _OURS not in text:
        raise SeqAuthoringError(f"{dest} holds another skill of that name, which is not General Sequences': move it "
                                f"away, then run sequence skill again")


def write(dest: Path) -> None:
    """The skill's every file put into `dest`, over an earlier release's."""
    top = shipped()
    for rel in files(top):
        path = dest / rel
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((top / rel).read_bytes())
        except OSError as exc:
            raise SeqAuthoringError(f"the skill could not be written into {dest}: {exc.strerror or exc}") from exc


def run(everywhere: bool = False) -> int:
    """`sequence skill [--global]`: both folders written, none where either holds another's skill; then who reads them,
    what to ask, and - for an assistant that ran this itself, whose list of skills was read before it - which file to
    read now."""
    to = places(everywhere)
    for dest in to:
        _refuse_others(dest)
    for dest in to:
        write(dest)
    print(f"wrote {to[0]}/ (Claude Code) and {to[1]}/ (Codex, Cursor, Gemini CLI, GitHub Copilot)")
    print('next: in your policy\'s repository, ask your coding assistant to "Deploy this policy with General '
          'Sequences."')
    print(f"an assistant that ran this itself: read {to[0] / 'SKILL.md'} now, and follow it")
    return 0
