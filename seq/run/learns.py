"""
What becomes of where the arm missed: it records the job there by itself, and is trained on that.

In one sentence: the recordings it learned from, read beside the run where they are on this computer (reads) → once the run is over, a
line for R, with how long that takes and what it costs (goes) → R: its owner is asked whether the platform may train on these, this once,
with nobody there, and says yes on its page (_allowed) → the arm up at its start, and records.records() does as many as the platform says it
takes → they go into the account by the key that is here (adds.py) → the platform trains on them by itself, which is asked for before it
is said (_trains); or they are told where to press Train again.

WHY the key here cannot allow that: it lies where a shop's floor can read it, and a training is its owner's money. It adds recordings of
this one policy, on which the platform spends no more than its owner said yes to; what is learned runs here once somebody presses 1
(newer.py).
WHY this once and not each time from then on: of three who read it, two would not have it spend by the month. Whoever has it train
by itself each month said so on that page, and is not asked.
WHY not offered to one that did nine of ten: it is no better for more of the same.
"""
from __future__ import annotations

import contextlib
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import quote

from seq.run import alone, find, lerobot_here, more
from seq.run.keys import CTRL_C, ENTER, about

MANY = 80

_SURE, _OF = 10, 10
_READS_S = 20.0
_ASKS_S, _SAYS_S = 3.0, 150.0
_NOBODYS = "camera", "dark", "asleep", "locked"


class Learns:
    """That of one run (command._Run), from its recordings read to what is said last."""

    def __init__(self, run: Any) -> None:
        self.run = run
        self.taught: Any = None
        self._open = False
        self.did = False
        self._reading: Optional[threading.Thread] = None

    @property
    def offers(self) -> bool:
        """Whether R is there, once its shift is over."""
        return self._open and self.taught is not None and not self.run.went_back and self._missed() is not None

    def reads(self) -> None:
        """Beside all that is asked first: whatever is wrong with the recordings, R is not offered, and the log says why."""
        self._reading = threading.Thread(target=self._reads, daemon=True, name="seq-run-learns")
        self._reading.start()

    def _reads(self) -> None:
        from seq.run import practise, recorded_places

        run = self.run
        try:

            self._open = bool(run.platform.trains(run.newer.runs, goes=True))
            one = run._recorded(lerobot_here.home()) if self._open else None
            if one is not None:
                self.taught = practise.Taught.of(recorded_places.episodes(one.at, run.needs, run.arm), run.arm, run.needs.hz)
        except ValueError as why:
            print(f"it cannot record by itself: {why}", file=sys.stderr)
        except Exception:
            traceback.print_exc()

    def _read(self) -> bool:
        if self._reading is not None:
            self._reading.join(_READS_S)
        return self._open and self.taught is not None



    def _left(self) -> Any:
        """What was recorded here last, records.Left, where its window was closed or its power went before that was seen to."""
        from seq.run import records

        left = records.left(self.run)
        return None if left is None or not left.kept or self.run.answers.said.get("added") == [left.recording_id, left.kept] else left

    def left_off(self) -> Optional[str]:
        """The words of the key that goes on with it, where there is more to record."""
        left = self._cut_off()
        return None if left is None else _GOES_ON.format(left.kept, left.of)

    def _cut_off(self) -> Any:
        """_left(), where there is more to record and they were not asked about it before a run yet: at the end of one R goes on with it."""
        left = self._left()
        return None if left is None or left.kept >= left.of or self.run.answers.said.get("not_now") == left.recording_id else left

    def goes_on(self) -> bool:
        """Before its GPU is started: one that was cut off, gone on with where they want that. Whether it was: this run is over then."""
        run, left = self.run, self._cut_off()
        if left is None or not self._read():
            return False
        said = self._says()
        if not run.up:
            run.screen.say("", f"     {left.kept} of {left.of} were recorded when it stopped.")
            if not self._wanted(said, left.of - left.kept, "it goes on with that", "leave that, and run it"):
                with contextlib.suppress(OSError):
                    run.answers.keep(not_now=left.recording_id)
                return False
        self._records(self._allowed(said), left.of, left)
        return True



    def goes(self) -> None:
        """Offered, and done where they press R. The arm lies, or stands as it always does; nothing is billed meanwhile."""
        run, left = self.run, self._left()
        if left is not None and left.kept >= left.of and self._read():
            run._give_back()
            self._sends(left, self._says())
            return
        missed = self._missed()
        if missed is None or run.went_back or not self._read():
            return
        run._give_back()
        if run.alone.mail is not None:
            run.alone.mailed()
            run.alone.mail = None
        said = self._says()
        many = left.of if left is not None else said.get("record") or MANY
        if self._wanted(said, many - (left.kept if left is not None else 0), f"{missed}it records {{}} more by itself, to miss less", "finish"):
            self._records(self._allowed(said), many, left)
        elif not run.up and run.arm.turns_off:
            run.screen.say(f"       To go on:  {run.again}")

    def _missed(self) -> Optional[str]:
        """What stands before the offer: "" where it missed; None where it did nine of ten. One left at the end looks to an arm that
        does not see the table as an empty table does, and there they say which it is."""
        shift = self.run.alone.shift
        if self.run.tries.missed:
            return ""
        if shift is None or not shift.picks:
            return None
        before = shift.empty + shift.drops - shift.row
        if shift.left or not shift.done and shift.row or before * _OF > shift.done + before:
            return ""
        last = shift.over == alone.NOTHING_LEFT and shift.row and shift.left is None
        return "if one is left there: " if last and shift.done < _SURE else None

    def _wanted(self, said: Dict[str, Any], many: int, does: str, other: str) -> bool:
        """The offer of `many` more, and whether R was pressed."""
        run, costs = self.run, self._costs(said)
        then = "it trains" if _by_itself(said) else "it can train" if said.get("asks_at") else "you have it train"
        run.screen.say("", f"       R       {does.format(many)}: about {about(many * self.taught.round_s)}, free. Then {then} on them"
                       f"{f': {costs}' if costs else ''}. Put one piece in its gripper, and you can leave", f"       Enter   {other}", "")
        return run._press("       ", "rR" + ENTER + CTRL_C) in ("r", "R")

    def _allowed(self, said: Dict[str, Any]) -> Dict[str, Any]:
        """`said` (_says) once its owner was asked whether the platform may train on these with nobody there: they say yes on its page,
        signed in there, and this waits till the platform knows. With any key it goes on without."""
        from sequence_ai.errors import SequencesError

        run, at, usd, most = self.run, said.get("asks_at"), said.get("usd"), said.get("most_usd")
        if _by_itself(said) or not at or not usd or not most:
            return said
        run.screen.say("", f"       To train on them while you are away it needs your yes, this once: about ${usd:.2f}, at most ${most:.2f}.", "",
                       "       T       the Training page opens: press Yes there",
                       "       Enter   not now: it records, and then says where to press Train again", "")
        if run._press("       ", "tT" + ENTER + CTRL_C) not in ("t", "T"):
            return said
        page = f"{run.platform.console}/training/?run={quote(at, safe='')}&once=1"
        run.screen.say("", "       The page is open. Press Yes there:" if find.shown(page) else
                       "       Open this page, here or on your phone, and press Yes:", f"    {page}", "")
        run.keys.fresh()
        while not run.keys.pressed():
            run.screen.live("       Waiting for your yes. Any key here: it records, and does not train.")
            time.sleep(_ASKS_S)
            try:
                now = run.platform.trains(run.newer.runs, goes=True)
            except SequencesError as exc:
                print(repr(exc), file=sys.stderr)
                continue
            if _by_itself(now):
                run.screen.say("       Yes: it trains on them by itself, this once.")
                return {**said, "once": True}
        run.screen.say("       Without it, then. Once it has recorded, this says where to press Train again.")
        return said

    def _says(self) -> Dict[str, Any]:
        """What the platform says of its next training (Platform.trains). {} where it says nothing."""
        from sequence_ai.errors import SequencesError

        try:
            return self.run.platform.trains(self.run.newer.runs)
        except SequencesError as exc:
            print(repr(exc), file=sys.stderr)
            return {}

    @staticmethod
    def _costs(said: Dict[str, Any]) -> str:
        seconds, usd = said.get("seconds"), said.get("usd")
        return f"about {about(seconds)}, ${usd:.2f}" if seconds and usd else ""



    def _records(self, said: Dict[str, Any], many: int, left: Any = None) -> None:
        """`many` in all, on from what is `left` of an earlier time or from where a key or a fault stopped it; then what was recorded
        put to use."""
        from seq.run import command, records

        run, over, why = self.run, False, None
        run.tries.over(None)
        kept, folder, recording = (left.kept, left.folder, left.recording_id) if left is not None else (0, None, "")
        missed, then = records.missed_poses(run), "then it trains on them" if _by_itself(said) else ""
        stopped = run._begin(["       Take away all the pieces, those in their place too. Leave the rest of the table as it is until it has recorded.", "",
                              "       Press Enter, and the arm goes slowly to where your recordings begin: about "
                              f"{about(run.drive.seconds_to(run._at_start()))}."])
        if stopped is not None and not run.up:
            return
        while True:
            if stopped is None and not over:
                its = records.records(run, self.taught, missed, many - kept, tell=self._tells, then=then, recording_id=recording)
                kept, folder, recording, stopped, why = kept + its.kept, its.folder or folder, its.recording_id, its.stopped, its.why
                over = stopped is None
            if stopped is None:
                stopped = self._ends()
            if stopped is None:
                break

            run.alone.standing = stopped if stopped.what in _NOBODYS and run.alone.lies() else None
            key = run._menu(stopped, goes_on="lie down" if over else _GOES_ON.format(kept, many))
            if key == command.NOBODY:
                run.screen.say(f"       {time.strftime('%H:%M')}   {run.alone._warmed()}")
                stopped = run.alone.puts_down()
                if stopped is None:
                    over, why = True, records.HOT if kept < many else why
                    break
                continue
            if key == "1":
                stopped = None if over else run._go(run._at_start())
                continue
            stopped, done = run._does(key)
            if done:
                break
        self.did = True
        if over and why == records.ROBOT:
            return
        if why != records.HOT and (folder is None or not kept):
            run.screen.say("", "       None of it is kept. To record more yourself:", "    https://generalsequences.com/docs/run/arm/#misses")
        elif kept < many:
            run.screen.say("", f"       {kept} of {many} are recorded. {'Let it cool, then type this here to go on:' if why == records.HOT else 'To go on, type this here:'}",
                           f"       {run.again}")
        else:
            self._sends(records.left(run), said)

    def _ends(self) -> Any:
        """With nobody there: down as it lay before, whatever is in its gripper; an arm with brakes stands as it always does."""
        run = self.run
        if run.ur is not None:
            run.ur.over()
        elif run.up and run.alone.lies():
            run.alone.nobody = True
            try:
                stopped = run._lie_down(keeps=True)
            finally:
                run.alone.nobody = False
            if stopped is not None:
                return stopped
            try:
                run.arm.release()
            finally:
                run.up = run._holds()
        return None

    def _tells(self, told: Any) -> None:
        """Called by records(), on a thread of its own, for each stop that waits for somebody, whose mail goes out now; and for the last
        one recorded, whose mail waits until it is known what becomes of them (_mails)."""
        from seq.run.recording_mail import notice

        if told.why is not None:
            notice(self.run.platform, self.run.newer.runs, told)



    def _sends(self, left: Any, said: Dict[str, Any]) -> None:
        """Into the account, then to its next training. Where the power goes before all of that is done, the next run does it again: what
        is there is not sent twice, and the same mail is no second one."""
        run = self.run
        self.did = True
        lies = run.arm.turns_off and not run.up
        run.screen.say("", f"       {left.kept} recorded." + (" It lies down, its motors off." if lies else ""))
        if self._in(left.folder):
            now = self._begins()
            becomes = "auto" if self._trains(left.kept, now, self._costs(said)) else "few" if now.get("least") else "manual"
            if self._mails(left.done, becomes):
                run.answers.keep(added=[left.recording_id, left.kept])
        else:
            self._by_hand(left.folder)
            self._mails(left.done, "local")

    def _in(self, folder: Path) -> bool:
        """Whether they are all in the account. Gone on with for as long as the line is out: any key ends that, and Ctrl-C the rest."""
        from sequence_ai.errors import SequencesError

        run, goes = self.run, self.run.platform.adds(self.run.newer.runs, folder)
        run.keys.fresh()
        try:
            for share, reached in goes:
                run.screen.live(f"       Sending them to your account ... {share:.0%}" if reached else
                                "       They go in as soon as the internet is back. Any key closes this.")
                came = run.keys.came()
                if CTRL_C in came or came and not reached:
                    return False
        except (SequencesError, OSError) as exc:
            print(repr(exc), file=sys.stderr)
            return False
        finally:
            goes.close()
        return True

    def _begins(self) -> Dict[str, Any]:
        """What the platform says of its next training, asked until one with these in it goes, or it says why none does."""
        from sequence_ai.errors import SequencesError

        run, until, said = self.run, time.monotonic() + _SAYS_S, {}
        run.keys.fresh()
        while True:
            try:
                said = run.platform.trains(run.newer.runs, goes=True) or said
            except SequencesError as exc:
                print(repr(exc), file=sys.stderr)
            if not _by_itself(said) or _with_these(said) or said.get("said") or time.monotonic() > until or run.keys.pressed():
                return said
            run.screen.live("       They are in your account. Its training begins ...")
            time.sleep(_ASKS_S)

    def _trains(self, kept: int, said: Dict[str, Any], costs: str) -> bool:
        """What becomes of them, said; whether it trains on them with nobody's key."""
        run, costs = self.run, f": {costs}" if costs else ""
        if (_by_itself(said) or _with_these(said)) and not said.get("said"):
            to = run.platform.mails_to
            run.screen.say(f"       It trains on them {'now' if _with_these(said) else 'by itself'}, in the cloud{costs}.",
                           f"       {f'We mail {to} when it is ready. Then' if to else 'Once its page says that it is ready,'} type this here:",
                           f"       {run.again}")
            return True
        why, few = said.get("said"), said.get("least")
        run.screen.say("       They are in your account." + (f" {why.rstrip('.')}." if why else f" {kept} are too few to train on." if few else "")
                       + ("" if few else f" To train on them, press Train again{'' if why else costs}"), *(
                           ["       To record more, type this here, and press R again:", f"       {run.again}"] if few else
                           [f"    {self._page()}&there=1"]))
        return False

    def _by_hand(self, folder: Path) -> None:
        """What did not get there is still in its folder, which its page takes from a hand as well."""
        there = more.shown(folder)
        self.run.screen.say(f"       They could not be sent now. Drop {'the folder ' + folder.name + ', in the window that just opened,' if there else 'this folder'} "
                            "into the page under it, and press Train again:", *([] if there else [f"    {folder}"]), f"    {self._page()}")

    def _page(self) -> str:
        return f"{self.run.platform.console}/training/new/?more={quote(self.run.name, safe='')}"

    def _mails(self, told: Any, upload: str) -> bool:
        """The mail about all of them recorded, `told` as that was; None where they are not all. Whether there is none left to go out."""
        from seq.run.recording_mail import notice

        run = self.run
        if told is None:
            return True
        run.alone.mail = mail = notice(run.platform, run.newer.runs, told, upload=upload)
        if mail is None:
            return True
        run.alone.mailed()
        return bool(mail.over.is_set())


_GOES_ON = "go on recording: {} of {} are done"


def _by_itself(said: Dict[str, Any]) -> bool:
    """Whether the platform trains on what is added with nobody's key: each time, or this once."""
    return bool(said.get("by_itself") or said.get("once"))


def _with_these(said: Dict[str, Any]) -> bool:
    """Whether a training goes that has what was added last."""
    return bool((said.get("goes") or {}).get("with_added"))
