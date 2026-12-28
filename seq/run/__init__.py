"""
`sequence run <name>`: a policy of yours on the robot this computer has.

In one sentence: what the policy reads and answers, as its training wrote it down (needs.py) → the arm and the cameras
of this computer that are the ones it was recorded with (arms.py and cameras.py, through the LeRobot installed here) →
one answer with nothing moved → Enter → the arm goes slowly to where its recordings start and the policy drives it
(loop.py) → any key, or anything lost on the way, and the arm holds where it is.

WHY nothing here is imported by sequence_ai, or by the other commands: LeRobot, OpenCV and a serial port are the
robot's computer's alone, and only `sequence run` needs them.
"""
