"""
The arm moved, and stopped: what `sequence run` does between two keys.

In one sentence: go() takes the arm slowly to a pose → work() reads the joints and writes one goal a step, at the rate
its recordings were made at, while a thread of its own asks the policy for the next answer → each answer goes on from
the row its picture has got to by now → a key, or anything lost or wrong, and nothing more is written: the motors keep
their torque and hold the last goal they were given.

WHY that goal, and not where the arm reads as it stops: a motor carries its arm's weight a few degrees under its goal,
so a goal set to the reading sinks by as much, and again at every stop. Only a joint that leans on something - the
table, a hand - is told to stay where it is, so that it stops pressing. An arm that brakes by itself is told to first
(Arm.stop), and its goal is asked of it afresh once it is held again.
WHY two threads: the one at the motors waits for no network, so a key stops the arm within a step whatever becomes of
an answer.
WHY it waits for a key once answers stay away, and goes on by itself only where its owner said so (Drive.goes_on): whoever
sees an arm stand reaches in. Told to, it says that it waits, counts down before it moves again, and begins gently, from what
it sees then: an answer to a picture from before may be of a pen that somebody took meanwhile.
WHY an answer too far from the arm to go after is asked for again, once, and only then stops it: it answers a picture of
half a second ago, and the arm went on since then by the one before, to the other side of the table maybe.
WHY the limits are the recordings': whoever runs the arm has seen it go that far and that fast. The policy's own numbers
bound nothing.
WHY the arm has a limit besides its joints': people move one joint at its fastest, not all of them. All at once, each
within its own, they take an SO-101's fingertip 6 to 26 cm in one step; and one frame a recording lost makes a joint's
own several times too wide. So this limit is one number for every policy (_FAST).
"""
from __future__ import annotations

import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from seq.run.needs import Needs, _and
from seq.run.robot import TICK as _TICK
from seq.run.robot import Arm, Cameras, Halt, Lost, Picture, TakenOver
from sequence_ai._core.daemons import Daemons, finished
from sequence_ai.act.gate import gate_of
from sequence_ai.errors import SequencesError, StepRefused, Unavailable


KEY, ARM, TAKEN, CAMERA, DARK, ANSWER, POLICY = "key", "arm", "taken over", "camera", "dark", "no answer", "policy"
FURTHER, FASTER, HELD, ASLEEP, LOCKED, TURNED = "further", "faster", "held back", "asleep", "locked", "turned"
BACK = "back"


_NEAR = 3.0
_BEHIND, _BEHIND_S = 12.0, 0.4
_CHASE = 10

_SLOW, _SLOWEST = 30.0, 10.0

_PAST = 10.0
_GO_S, _SETTLE_S = 2.0, 2.0
_EASE_S = 1.0
_READS = 3
_NO_PICTURE_S = 1.0
_NO_ANSWER_S = 2.0


_FIRST_ANSWER_S = 5.0


_WAITS_S, _BACK_S = 300.0, 3.0
_ASKS_S = 1.0
_ASLEEP_S = 1.0
_NAP_S = 0.002




_FAST, _GENTLE = 1.0, 0.25
_ASTRAY = 0.3


@dataclass(frozen=True)
class Stopped:
    """The arm stands still, its torque on."""

    why: Optional[str] = None
    what: str = KEY
    part: Optional[str] = None
    error: Optional[BaseException] = None
    seconds: float = 0.0

    @classmethod
    def by(cls, lost: Lost) -> "Stopped":
        """An arm that no longer answers, or one that somebody beside it has taken over."""
        return cls(str(lost), TAKEN if isinstance(lost, TakenOver) else ARM)

    @property
    def lost(self) -> bool:
        """Whether the arm itself no longer answers: its motors hold what they have, and nothing more reaches them."""
        return self.what == ARM


def asleep(seconds: float) -> Stopped:
    return Stopped(f"this computer stood still for {seconds:.1f} seconds, asleep or too busy.", ASLEEP, seconds=seconds)


class _Stop(Exception):
    def __init__(self, stopped: Stopped) -> None:
        super().__init__(stopped.why)
        self.stopped = stopped


@dataclass(frozen=True)
class Bounds:
    """How far and how fast each joint may be taken, in arm.names' order."""

    low: np.ndarray
    high: np.ndarray
    least: np.ndarray
    most: np.ndarray

    max_step: np.ndarray
    reach: np.ndarray
    slow: np.ndarray
    limits: Dict[str, Any]
    points: Callable[[np.ndarray], np.ndarray]

    @classmethod
    def of(cls, needs: Needs, arm: Arm) -> "Bounds":
        """Halt where `needs` lacks a number that bounds the arm, and where its joints or how far they went are not
        this arm's."""
        state, action = needs.state, needs.action
        lacking = [what for what, said in (
            ("how far each joint went in its recordings", (state.low, state.high)),
            ("how far each was told to go in them", (action.low, action.high)),
            ("how fast each was moved in them", (needs.max_step,)),
        ) if any(numbers is None for numbers in said)]
        if lacking:
            raise Halt(f"{needs.policy} does not say {_and(lacking)}: nothing would keep its arm from going further.")
        strange = sorted(set(arm.names) ^ set(action.names) | set(state.names) - set(arm.names))
        if strange:
            raise Halt(f"{needs.policy} and this arm do not have the same joints: only one of them has "
                       f"{_and([_joint(name) for name in strange])}.")
        assert state.low is not None and state.high is not None and needs.max_step is not None
        assert action.low is not None and action.high is not None
        order = [action.names.index(name) for name in arm.names]
        low, high = action.low[order], action.high[order]
        for at, name in enumerate(arm.names):
            if name in state.names:
                was = state.names.index(name)
                low[at], high[at] = min(low[at], state.low[was]), max(high[at], state.high[was])
        more = np.maximum((high - low) / 10, _NEAR)
        least, most = np.maximum(low, arm.low) - more, np.minimum(high, arm.high) + more
        low, high = np.maximum(low - more, arm.low), np.minimum(high + more, arm.high)
        if (low >= high).any():
            raise Halt(f"{_joint(arm.names[int(np.argmax(low >= high))])} was recorded where this arm cannot go: it is "
                       "not calibrated as it was then.")
        max_step = needs.max_step[order] / arm.hurries
        reach, slow = np.maximum(_CHASE * max_step, _BEHIND), np.clip(max_step * needs.hz / 2, _SLOWEST, _SLOW)
        limits = {"unit": "units", "low": (arm.low - _PAST).tolist(), "high": (arm.high + _PAST).tolist(),
                  "max_step": np.maximum(max_step, slow * _TICK).tolist()}
        return cls(low=low, high=high, least=least, most=most, max_step=max_step, reach=reach, slow=slow, limits=limits,
                   points=arm.points)

    def travel(self, begin: np.ndarray, end: np.ndarray) -> float:
        """How far the one of them goes that goes furthest between two poses, in meters."""
        return float(np.linalg.norm(self.points(end) - self.points(begin), axis=-1).max())


class Drive:
    """
    The arm and its cameras, moved by the thread that calls go() and work(). Both take the arm's weight first
    (arm.hold()), and return with it held.

    policy      what sequence_ai.connect() returned; None, or another, whenever neither is running: go() needs none, as
                an arm is laid down whatever became of the connection
    pressed     whether a key was pressed since it was last asked. It is asked all the time, and never waits
    tell        called each step: "go" and the seconds left, "work" and the seconds it has worked; "waits" and the seconds
                that no answer came for, and "back" and those until it moves again (goes_on)
    locked      whether the screen is locked, and a key pressed there comes to nothing. Asked as often as `pressed`
    kept        told of each goal the policy had written: when the joints were read, where they were, what the cameras
                saw, and the goal. It never raises, and never waits
    """

    def __init__(self, needs: Needs, arm: Arm, cameras: Cameras, policy: Any, task: Optional[str],
                 pressed: Callable[[], bool], tell: Optional[Callable[[str, float], None]] = None,
                 locked: Callable[[], bool] = lambda: False, kept: Optional[Callable[..., None]] = None) -> None:
        self.policy = policy
        self.bounds = Bounds.of(needs, arm)
        gate = gate_of(arm.write, self.bounds.limits)
        assert gate is not None
        self.gate = gate
        self.goal: Optional[np.ndarray] = None
        self.goes_on = False
        self.asks = False
        self.left = False
        self.shows: Optional[Callable[[Dict[str, Picture]], Dict[str, Picture]]] = None

        self.watch: Optional[Callable[[float, np.ndarray, np.ndarray], Optional[str]]] = None

        self._needs, self._arm, self._cameras, self._task = needs, arm, cameras, task
        self._pressed, self._locked, self._tell = pressed, locked, tell or (lambda phase, seconds: None)
        self._fast, self._gentle = _FAST / arm.hurries, _GENTLE / arm.hurries
        self._kept = kept or (lambda at, joints, pictures, goal: None)
        self._order = [needs.action.names.index(name) for name in arm.names]
        self._body = np.array(["gripper" not in name for name in arm.names])
        self._asking = Daemons(1, "sequence-run-ask")
        self._asked: Optional["Future[Any]"] = None
        self._begin()

    def ask(self) -> np.ndarray:
        """One answer to what the robot sees now, with nothing moved: its rows, in arm.names' order. Halt for an answer
        that is not for this arm, Lost where a motor or a camera does not answer. What the policy raises is raised."""
        until = time.monotonic() + _FIRST_ANSWER_S
        while True:
            pictures, missing = self._pictures()
            if missing is None:
                break
            if time.monotonic() > until:
                raise Lost(f"the {missing} camera sends no picture. Push its cable in again.")
            time.sleep(_NAP_S)
        asked = self._ask(self._arm.read(), pictures)
        finished([asked])
        rows: np.ndarray = asked.result()
        self._agree()
        return rows

    def sees(self) -> bool:
        """Whether every camera sends pictures now."""
        return self._pictures()[1] is None

    def seconds_to(self, pose: np.ndarray) -> float:
        """How long go(pose) takes from here."""
        at = self._arm.read() if self.goal is None or self._arm.loose() else self.goal
        return self._ticks(at, self._within(pose)) * _TICK

    def go(self, pose: np.ndarray) -> Optional[Stopped]:
        """The arm taken slowly to `pose`: None once it stands there. Not moved at all where it is not to be taken there
        (Arm.turned)."""
        return self._until_stopped(lambda: self._slowly(pose))

    def work(self) -> Stopped:
        """The arm moved as its policy says, until it is stopped. Called again, it begins from a new picture; after a
        stop of the arm's own, by a slow way to where the policy has it (Arm.gently)."""
        stopped = self._until_stopped(self._play)
        assert stopped is not None
        return stopped



    def _until_stopped(self, moves: Callable[[], None]) -> Optional[Stopped]:
        self._begin()
        try:
            self._take()
            moves()
            return None
        except _Stop as stop:
            stopped = stop.stopped
        except Lost as lost:
            stopped = Stopped.by(lost)
        except Halt as halt:
            stopped = Stopped(" ".join(halt.lines), POLICY, error=halt)
        except StepRefused as refused:
            stopped = Stopped(f"a step was refused before the motors: {refused.message}", POLICY, error=refused)
        except BaseException:
            self._stand()
            raise
        self._stand()
        return stopped

    def _stand(self) -> None:
        """Nothing more is written: each motor holds the goal it has, but for a joint that leans on something."""
        if self._arm.stop():
            self.goal = None
        try:
            if self.goal is not None:
                once, joints = self._arm.read(), self._arm.read()
                goal = self._not_leaning(joints)
                if goal is not self.goal and np.abs(once - joints).max() < _NEAR:
                    self.gate.reset(goal)
                    self._write(goal)
        except (Lost, StepRefused):
            pass
        if self._asked is not None and not self._asked.done() and self.policy is not None:
            self.policy.interrupt()

    def _not_leaning(self, joints: np.ndarray) -> np.ndarray:
        """The goal, but a joint of the body far from it told to stay where it is; the goal itself where none is far.
        Never a gripper: it holds something by not getting to its goal, and drops it otherwise."""
        assert self.goal is not None
        leans = self._body & (np.abs(self.goal - joints) > _BEHIND)
        return np.where(leans, joints, self.goal) if leans.any() else self.goal

    def _take(self) -> None:
        """The arm's weight taken, and the goal its motors have from here on."""
        self._arm.hold()
        before = None
        while True:
            joints = self._look(_TICK)
            if joints is not None and before is not None and np.abs(joints - before).max() < _NEAR:
                break
            before = joints
        self.goal = self._arm.goal()
        self.goal = self._not_leaning(joints)
        past = np.maximum(self._arm.low - joints, joints - self._arm.high)
        if past.max() > _PAST:
            joint = _joint(self._arm.names[int(np.argmax(past))])
            raise _Stop(Stopped(f"{called(joint)} is further than it was calibrated to go. Calibrate the arm again.", FURTHER,
                                joint))
        self.gate.reset(self.goal)

    def _write(self, goal: np.ndarray) -> None:
        self.gate.move(goal)
        self.goal, self._wrote = goal, time.monotonic()

    def _towards(self, aim: np.ndarray, furthest: np.ndarray, meters: float) -> None:
        """The goal one step on to `aim`: no joint by more than its `furthest`, no part of the arm by more than so many
        `meters`. Past either every joint does the same share of its way: joints that kept a hand level together push it
        into the table one by one. By itself goes a gripper, and a joint that is near: its noise would hold the arm."""
        assert self.goal is not None
        ahead = aim - self.goal
        far = self._body & (np.abs(ahead) > _NEAR) & (furthest > 0)
        step = np.clip(ahead * (furthest[far] / np.abs(ahead[far])).min(initial=1.0), -furthest, furthest)
        while (travel := self.bounds.travel(self.goal, self.goal + step)) > meters:
            step = step * (0.99 * meters / travel)
        self._write(self.goal + step)



    def _begin(self) -> None:
        self._clocks = time.time(), time.monotonic()
        self._stepped = self._wrote = time.monotonic()
        self._unread = 0
        self._behind: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def _look(self, step_s: float) -> Optional[np.ndarray]:
        """Where the joints are: None where they could not be read this once, and then this step writes nothing."""
        self._heed()
        was, self._clocks = self._clocks, (time.time(), time.monotonic())

        gone = max(now - before for now, before in zip(self._clocks, was))
        if gone > _ASLEEP_S + step_s:
            raise _Stop(asleep(gone))
        try:
            joints = self._arm.read()
        except Lost:
            self._unread += 1
            if self._unread >= _READS:
                raise
            return None
        self._unread = 0
        return joints

    def _heed(self) -> None:
        if self._pressed():
            raise _Stop(Stopped())
        if self._locked():
            raise _Stop(Stopped("this screen was locked, and no key pressed there reaches the arm.", LOCKED))

    def _pause(self, step_s: float) -> None:
        """To this step's end, a key heard meanwhile. The next begins a whole step after this one did, and most of one
        after its goal was written, however late that was: two goals right after one another are a jump of both."""
        until = max(self._stepped + step_s, self._wrote + 0.8 * step_s)
        while (left := until - time.monotonic()) > 0:
            self._heed()
            time.sleep(min(left, _NAP_S))
        self._stepped = time.monotonic()

    def _held_back(self, joints: np.ndarray, though_it_moves: bool) -> None:
        """Stops for a joint of the body that something keeps from its goal. work() is as fast as its recordings, where
        an arm is as far behind just by moving: there only a joint that hardly moves is held back."""
        assert self.goal is not None
        now = time.monotonic()
        since, at = self._behind or (np.full(len(joints), now), joints)
        far = self._body & (np.abs(self.goal - joints) > _BEHIND)
        afresh = ~far if though_it_moves else ~far | (np.abs(joints - at) > _NEAR)
        since = np.where(afresh, now, since)
        self._behind = since, np.where(afresh, joints, at)
        if (now - since).max() >= _BEHIND_S:
            joint = _joint(self._arm.names[int(np.argmin(since))])
            raise _Stop(Stopped(f"something holds {called(joint)} back.", HELD, joint))



    def _within(self, pose: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(pose, np.float64), self._arm.low, self._arm.high)

    def _ticks(self, at: np.ndarray, pose: np.ndarray) -> int:
        """How many goals the way takes with no joint and no part of the arm faster anywhere on it than go() may."""
        way = at + (pose - at) * _eased(np.linspace(0, 1, 101))[:, None]
        joints = (np.abs(np.diff(way, axis=0)) / self.bounds.slow).max()
        parts = np.linalg.norm(np.diff(self.bounds.points(way), axis=0), axis=-1).max() / self._gentle
        return int(np.ceil(max(100 * joints, 100 * parts, _GO_S) / _TICK))

    def _slowly(self, pose: np.ndarray) -> None:
        begin, end = self.goal, self._within(pose)
        assert begin is not None
        if (turned := self._arm.turned(end)) is not None:
            raise _Stop(Stopped(turned.said(), TURNED))
        joints = self._look(_TICK)
        if joints is not None:

            lets_go = ~self._body & (begin < joints) & (joints < end)
            begin = self.goal = np.where(lets_go, joints, begin)
            self.gate.reset(begin)
        ticks, tick = self._ticks(begin, end), 0
        while tick < ticks or np.abs(end - self.goal).max() > 1e-6:
            joints = self._look(_TICK)
            if joints is not None:
                self._held_back(joints, though_it_moves=True)
                tick = min(tick + 1, ticks)
                self._towards(begin + (end - begin) * _eased(tick / ticks), self.bounds.slow * _TICK,
                              self._gentle * _TICK)
                self._tell("go", (ticks - tick) * _TICK)
            self._pause(_TICK)
        there = still = time.monotonic()
        was = None
        while time.monotonic() - there < _SETTLE_S:
            joints = self._look(_TICK)
            if joints is not None:
                self._held_back(joints, though_it_moves=True)
                if was is None or np.abs(joints - was).max() > 0.5:
                    was, still = joints, time.monotonic()
                elif time.monotonic() - still >= 0.2:
                    break
            self._pause(_TICK)
        self._arm.gently = False



    def _play(self) -> None:
        self._agree()
        policy, step_s = self.policy, 1 / self._needs.hz
        gentle = np.minimum(self.bounds.slow * step_s, self.bounds.max_step)

        self._asked = ended = self._asking.submit(policy.end_episode)
        asked: Optional["Future[Any]"] = None
        asked_at, played = 0.0, 0
        rows: Optional[np.ndarray] = None
        row = 0
        dry = time.monotonic()
        began: Optional[float] = None
        approached = False


        waits, back, not_yet = False, None, 0.0
        worked: Optional[float] = None
        while True:
            joints = self._look(step_s)
            if joints is None:
                self._pause(step_s)
                continue
            self._held_back(joints, though_it_moves=False)
            pictures, missing = self._pictures()
            if missing is not None:
                raise _Stop(Stopped(f"the {missing} camera sends no new picture.", CAMERA, missing))
            now = time.monotonic()
            if asked is not None and asked.done():
                answer, asked = self._came_or_waits(asked, self.left or worked is not None), None
                if answer is None:
                    back, not_yet = None, now + _ASKS_S
                elif waits and back is None and self.asks:
                    raise _Stop(Stopped(None, BACK))
                elif waits and now - asked_at > _NO_ANSWER_S:
                    back = None
                elif waits and back is None:
                    back = not_yet = now + _BACK_S


                elif not (rows is None and asked_at < (back or dry)) and played < len(answer):
                    if waits:
                        began, approached, waits, back = None, False, False, None


                    if not approached and began is None and (self._arm.gently or self._far(answer[0])):
                        approached, gently = True, self._arm.gently
                        self._slowly(self._aim(answer[0]))
                        if gently:
                            self._take()
                        dry = time.monotonic()
                        continue
                    if played and self._beyond(self._aim(answer[played])) is not None:
                        rows, dry = None, now
                    else:
                        rows, row = answer, played
            if rows is not None and row >= len(rows):
                rows, dry = None, now
            if asked is None and ended.done() and now >= not_yet and (
                    rows is None or row >= (policy.action_chunk_replan_at or max(1, len(rows) // 2))):
                asked, asked_at, played = self._ask(joints, pictures), now, 0
            if rows is None:
                goes_on = self.goes_on and (self.left or worked is not None)
                within = _WAITS_S if goes_on else _FIRST_ANSWER_S if worked is None else _NO_ANSWER_S
                if now - dry > within:
                    raise _Stop(Stopped(f"no answer came for {within / 60:.0f} minutes. The internet is gone." if goes_on else
                                        f"no answer came for {within:.0f} seconds. The internet is slow or gone.", ANSWER))

                waits = waits or goes_on and now - dry > (_FIRST_ANSWER_S if worked is None and self.asks else _NO_ANSWER_S)
            else:
                began = now if began is None else began
                worked = worked or now
                share = min(1.0, (now - began) / _EASE_S)
                self._chase(rows[row], gentle + share * (self.bounds.max_step - gentle),
                            (self._gentle + share * (self._fast - self._gentle)) * step_s)
                self._kept(now, joints, pictures, self.goal)
                row, played = row + 1, played + 1
                if self.watch is not None and (word := self.watch(now, joints, self.goal)) is not None:
                    raise _Stop(Stopped(None, word))
            if waits:
                self._tell("waits", now - dry) if back is None or now >= back else self._tell("back", back - now)
            else:
                self._tell("work", 0.0 if worked is None else now - worked)
            self._pause(step_s)

    def _chase(self, row: np.ndarray, furthest: np.ndarray, meters: float) -> None:
        aim = self._aim(row)
        if (beyond := self._beyond(aim)) is not None:
            raise beyond
        self._towards(aim, furthest, meters)

    def _beyond(self, aim: np.ndarray) -> Optional[_Stop]:
        """The stop for an `aim` too far from the arm's goal to go after; None for any other."""
        assert self.goal is not None
        if (np.abs(aim - self.goal) > self.bounds.reach).any():
            return self._too_fast(aim - self.goal)
        if self.bounds.travel(self.goal, aim) > _ASTRAY:
            return _Stop(Stopped("it wanted to move the whole arm faster than 1 meter a second, and that is as fast as "
                                 "it may go.", FASTER))
        return None

    def _aim(self, row: np.ndarray) -> np.ndarray:
        past = np.where(self._body, np.maximum(self.bounds.least - row, row - self.bounds.most), 0)
        if past.max() > 0:
            joint = _joint(self._arm.names[int(np.argmax(past))])
            raise _Stop(Stopped(f"it wanted to move {called(joint)} further than you did in any recording, or further than "
                                "this arm is calibrated to go.", FURTHER, joint))
        return np.clip(row, self.bounds.low, self.bounds.high)

    def _far(self, row: np.ndarray) -> bool:
        return bool(np.abs(self._aim(row) - self.goal).max() > _BEHIND)

    def _too_fast(self, ahead: np.ndarray) -> _Stop:
        joint = _joint(self._arm.names[int(np.argmax(np.abs(ahead) / self.bounds.reach))])
        return _Stop(Stopped(f"it wanted to move {called(joint)} faster than you did in any recording.", FASTER, joint))



    def _agree(self) -> None:
        """Halt where the policy is served at another rate than it was recorded at: the arm would go so much faster."""
        served, recorded = self.policy.hz, self._needs.hz
        if served and abs(served - recorded) > recorded / 100:
            raise Halt(f"{self._needs.policy} was recorded at {recorded:g} steps a second, and answers for {served:g}.")

    def _pictures(self) -> Tuple[Dict[str, Picture], Optional[str]]:
        """The newest picture of each camera, and the name of one that has sent none for a second."""
        pictures = self._cameras.latest()
        oldest = time.monotonic() - _NO_PICTURE_S
        return pictures, next((camera.name for camera in self._needs.cameras
                               if camera.key not in pictures or pictures[camera.key].at < oldest), None)

    def _ask(self, joints: np.ndarray, pictures: Dict[str, Picture]) -> "Future[Any]":
        self._asked = asked = self._asking.submit(self._answer, self.policy, joints, pictures)
        return asked

    def _answer(self, policy: Any, joints: np.ndarray, pictures: Dict[str, Picture]) -> np.ndarray:
        """On the thread that asks: one question, and its answer's rows in arm.names' order."""
        if self.shows is not None:
            pictures = self.shows(pictures)
        policy.observe(self._needs.observation(dict(zip(self._arm.names, joints)), pictures, self._task))
        return self._needs.rows(policy.act())[:policy.action_chunk_valid_len, self._order]

    def _came_or_waits(self, asked: "Future[Any]", worked: bool) -> Optional[np.ndarray]:
        """_came(): None where the platform is not reached, and its owner had it go on by itself once it is."""
        try:
            return self._came(asked)
        except _Stop as stop:
            if self.goes_on and worked and isinstance(stop.stopped.error, Unavailable):
                return None
            raise

    def _came(self, asked: "Future[Any]") -> np.ndarray:
        """The answer to a question, or a stop that says what came instead."""
        try:
            return asked.result()
        except Halt as halt:
            raise _Stop(Stopped(" ".join(halt.lines), POLICY, error=halt)) from halt
        except SequencesError as error:
            raise _Stop(Stopped(error.message[:1].lower() + error.message[1:], POLICY, error=error)) from error
        except BaseException as error:
            raise _Stop(Stopped(f"it failed: {type(error).__name__}: {error}", POLICY, error=error)) from error


def _joint(name: str) -> str:
    """A joint as its motor is called: wrist_flex, of wrist_flex.pos."""
    return name.rsplit(".", 1)[0]


_PARTS = {"shoulder_pan": "base", "shoulder_lift": "shoulder", "elbow_flex": "elbow", "wrist_flex": "wrist",
          "wrist_roll": "wrist's turn", "gripper": "gripper"}


def called(joint: str) -> str:
    """A joint by what it is on an arm, and by its name, which its calibration and its log have: "its elbow (elbow_flex)",
    "its left elbow (left_elbow_flex)" of one of two arms; one that is not known here by its name alone."""
    side, _, name = joint.partition("_") if joint.startswith(("left_", "right_")) else ("", "", joint)
    part = _PARTS.get(name)
    return joint if part is None else f"its {side}{' ' * bool(side)}{part}" + (f" ({joint})" if joint != part else "")


def _eased(share: Any) -> Any:
    """`share` of a way, 0 to 1 at an even pace, begun and ended gently."""
    return share * share * (3 - 2 * share)
