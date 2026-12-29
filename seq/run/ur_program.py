"""
The programs for a Universal Robots arm's own controller: all that has to go on, or to stop, without this computer. One
moves the arm (program), and one lets a hand push it away (gives_way).

In one sentence: a goal comes every so often → the controller goes there in a straight line of the joints, as long as
the next is due, rounded off twice, a step 500 times a second → no goal, and it comes to rest at the last → no word from
this computer for QUIET seconds, or told to stop, and it brakes and ends.

WHY rounded off: 15 goals a second taken as they come are 15 jerks a second. A straight line from each to the next is
even, but turns at once; two low-pass filters after one another leave speed and acceleration without a jump, and never
take a joint past where the line went.
WHY never made up for: after a goal that came late the next is nearer behind it, and the arm, on its way to the first,
would hurry. It goes a twentieth faster than the goals did lately at most, and several that come at once take as long as
one after another.
WHY the limits are here as well as in loop.py: whatever sends the goals, late, twice at once or wrong, the fingertip
does not go faster than `fast` here. How fast it goes changes along a straight line of the joints: that is reckoned
piece by piece, and the way takes as long as at its fastest.
WHY an old goal moves nothing: the controller keeps what was last written to its registers after whoever wrote it is
gone, so each start has a number of its own and heeds only what came with that.
"""
from __future__ import annotations

from typing import Any, Sequence


_INTS, _FLOATS = 24, 24
WRITES = tuple(f"input_int_register_{_INTS + n}" for n in range(4)) + tuple(
    f"input_double_register_{_FLOATS + n}" for n in range(7))

READS = tuple(f"output_int_register_{_INTS + n}" for n in range(2))
STARTING, FOLLOWS, STOPPED, HEARD_NOTHING, GIVES_WAY = range(5)
FOLLOW, STOP, GIVE_WAY = 1, 2, 3

FAST, GENTLE = 1.0, 0.24

BRAKE = 8.0

CREEP = 0.1
HURRIES = 1.05
_GAIN, _AHEAD = 2000, 0.03
_PIECE, _PIECES = 0.2, 20



def program(start: int, quiet: float, smooth: float, fastest: Sequence[float], tip: Sequence[float],
            fast: float = FAST) -> str:
    """The program, for a start of this number: it ends itself after `quiet` seconds without a word, and takes no joint
    faster than its `fastest`, in radians a second. `smooth`: over how many seconds each filter rounds the line off.
    `tip`: where the fingertip is from the arm's end, in meters, and `fast` as fast as it may go, a second."""
    return _filled(
        _PROGRAM, start, quiet, FAST=fast, CREEP=CREEP, HURRIES=HURRIES, GAIN=_GAIN, AHEAD=_AHEAD, PIECES=_PIECES,
        PIECE=_PIECE, SMOOTH=round(smooth, 4), FASTEST=[round(f, 4) for f in fastest],
        TIP=", ".join(str(round(at, 5)) for at in tip), FOLLOWS=FOLLOWS, F6=_FLOATS + 6,
        F=", ".join(f"read_input_float_register({_FLOATS + n})" for n in range(6)))


def gives_way(start: int, quiet: float) -> str:
    """The program that lets the arm go for a hand to push it, as long as it is told so: `quiet` seconds without a word,
    or any other word than GIVE_WAY, and the arm holds itself where it is."""
    return _filled(_GIVES_WAY, start, quiet, GIVES_WAY=GIVES_WAY, GIVE_WAY=GIVE_WAY)


def _filled(text: str, start: int, quiet: float, **said: Any) -> str:
    said.update(START=start, QUIET=quiet, SLOWEST=round(1 / (2 * quiet), 3), BRAKE=BRAKE, STOP=STOP, STOPPED=STOPPED,
                HEARD_NOTHING=HEARD_NOTHING, I0=_INTS, I1=_INTS + 1, I2=_INTS + 2, I3=_INTS + 3)
    for name in sorted(said, key=len, reverse=True):
        text = text.replace("$" + name, str(said[name]))
    return text


_PROGRAM = """def sequence_run():
  tick = get_steptime()
  write_output_integer_register($I1, 0)
  write_output_integer_register($I0, $START)
  fastest = $FASTEST
  tip = p[$TIP, 0, 0, 0]
  line = get_target_joint_positions()
  once = line
  told = line
  goal = line
  way = [0, 0, 0, 0, 0, 0]
  left = 0
  share = tick / (tick + $SMOOTH)
  heard = 0
  taken = 0
  pace = 0
  silent = 0.0
  ends = 0
  rtde_set_watchdog("input_int_register_$I1", $SLOWEST, "stop")
  write_output_integer_register($I1, $FOLLOWS)
  while ends == 0:
    if read_input_integer_register($I0) == $START:
      word = read_input_integer_register($I1)
      if word != heard:
        heard = word
        silent = 0.0
      end
      number = read_input_integer_register($I2)
      if number != taken:
        next = [$F]
        seconds = read_input_float_register($F6)
        if number == read_input_integer_register($I2):
          seconds = seconds * (number - taken)
          taken = number
          apart = 0
          behind = 0
          turns = 0
          i = 0
          while i < 6:
            if norm(next[i] - goal[i]) > apart:
              apart = norm(next[i] - goal[i])
            end
            if norm(next[i] - line[i]) > behind:
              behind = norm(next[i] - line[i])
            end
            turns = turns + norm(next[i] - line[i])
            if norm(next[i] - line[i]) / fastest[i] > seconds:
              seconds = norm(next[i] - line[i]) / fastest[i]
            end
            i = i + 1
          end
          goal = next
          pace = 0.9 * pace
          if pace < $CREEP:
            pace = $CREEP
          end
          if apart / seconds > pace:
            pace = apart / seconds
          end
          if behind / ($HURRIES * pace) > seconds:
            seconds = behind / ($HURRIES * pace)
          end
          parts = floor(turns / $PIECE) + 1
          if parts > $PIECES:
            parts = $PIECES
          end
          at = get_forward_kin(line, tip)
          i = 1
          while i <= parts:
            to = get_forward_kin([line[0] + (goal[0] - line[0]) / parts * i, line[1] + (goal[1] - line[1]) / parts * i, line[2] + (goal[2] - line[2]) / parts * i, line[3] + (goal[3] - line[3]) / parts * i, line[4] + (goal[4] - line[4]) / parts * i, line[5] + (goal[5] - line[5]) / parts * i], tip)
            if point_dist(at, to) * parts / $FAST > seconds:
              seconds = point_dist(at, to) * parts / $FAST
            end
            at = to
            i = i + 1
          end
          left = ceil(seconds / tick)
          if left < 1:
            left = 1
          end
          i = 0
          while i < 6:
            way[i] = (goal[i] - line[i]) / left
            i = i + 1
          end
        end
      end
      if read_input_integer_register($I3) == $STOP:
        ends = $STOPPED
      end
    end
    silent = silent + tick
    if silent > $QUIET:
      ends = $HEARD_NOTHING
    end
    if left > 0:
      left = left - 1
      line = [goal[0] - way[0] * left, goal[1] - way[1] * left, goal[2] - way[2] * left, goal[3] - way[3] * left, goal[4] - way[4] * left, goal[5] - way[5] * left]
    end
    once = [once[0] + share * (line[0] - once[0]), once[1] + share * (line[1] - once[1]), once[2] + share * (line[2] - once[2]), once[3] + share * (line[3] - once[3]), once[4] + share * (line[4] - once[4]), once[5] + share * (line[5] - once[5])]
    told = [told[0] + share * (once[0] - told[0]), told[1] + share * (once[1] - told[1]), told[2] + share * (once[2] - told[2]), told[3] + share * (once[3] - told[3]), told[4] + share * (once[4] - told[4]), told[5] + share * (once[5] - told[5])]
    if ends == 0:
      servoj(told, t=tick, lookahead_time=$AHEAD, gain=$GAIN)
    end
  end
  stopj($BRAKE)
  write_output_integer_register($I1, ends)
end
"""

_GIVES_WAY = """def sequence_run():
  tick = get_steptime()
  write_output_integer_register($I1, 0)
  write_output_integer_register($I0, $START)
  heard = 0
  silent = 0.0
  ends = 0
  rtde_set_watchdog("input_int_register_$I1", $SLOWEST, "stop")
  freedrive_mode()
  write_output_integer_register($I1, $GIVES_WAY)
  while ends == 0:
    if read_input_integer_register($I0) == $START:
      word = read_input_integer_register($I1)
      if word != heard:
        heard = word
        silent = 0.0
      end
      if read_input_integer_register($I3) != $GIVE_WAY:
        ends = $STOPPED
      end
    end
    silent = silent + tick
    if silent > $QUIET:
      ends = $HEARD_NOTHING
    end
    sync()
  end
  end_freedrive_mode()
  stopj($BRAKE)
  write_output_integer_register($I1, ends)
end
"""
