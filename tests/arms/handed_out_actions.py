"""
Every action() that an official arm was handed out with while it asked a step's grippers for their own truth, word for
word, from every version of each: a robot's folder may hold any of them (sequence_ai/arms/handed_out.py knows them by
their text). Read by tests/test_gripper_closed.py, which writes them into an arm's arm.py. A formatter that touches one
turns its test red.
"""
from itertools import compress
from types import SimpleNamespace


def _steps(arm, native):
    return [native] if isinstance(native, dict) else list(native)


urdf_arm = SimpleNamespace(_steps=_steps)


class Kit:
    """What those read of their arm: two joints and a gripper, on a robot that sends joints."""

    names = arm = ["shoulder", "elbow"]
    own, groups, guards, gripper = [True, True], None, (), "jaw"

    def __init__(self):
        pass

    def observation(self, raw):
        return raw


class OneStep(Kit):
    """An arm.py's own, of one step: its first."""

    def action(self, native, state):
        """The policy's step as your arm's: its joints, in the order observation() took them, and its gripper."""
        step = {"joints": [value for name, value in zip(self.names, native["joints"]) if name in self.arm]}
        if native.get("grippers"):
            step["gripper"] = native["grippers"][0]
        if native.get("thinking"):
            step["thinking"] = True
        return step


class Steps(Kit):
    """An arm.py's own, of a step or a list of them: so101's version 5, as the others' of its day."""

    def action(self, native, state):
        """The policy's answer as your arm's: each step - every joint of the robot, and its grippers - as
        the arm's joints, in the order observation() took them, and its gripper. A list of steps, as the robot
        agents answer, comes back a list as long; one step, a dict, comes back as one."""
        steps = [native] if isinstance(native, dict) else native
        out = []
        for one in steps:
            step = {"joints": [value for name, value in zip(self.names, one["joints"]) if name in self.arm]}
            if one.get("grippers"):
                step["gripper"] = one["grippers"][0]
            if one.get("thinking"):
                step["thinking"] = True
            out.append(step)
        return out[0] if isinstance(native, dict) else out


class Checked(Kit):
    """An arm.py's own, each step checked: so101's version 6."""

    def action(self, native, state):
        """The policy's answer as your arm's: each step - every joint of the robot, and its grippers - as
        the arm's joints, in the order observation() took them, and its gripper. A list of steps, as the robot
        agents answer, comes back a list as long; one step, a dict, comes back as one."""
        out = []
        for one in _steps(self, native):           # each step checked, or an error saying why it is not this arm's
            step = {"joints": list(compress(one["joints"], self.own))}      # the arm's own, in their order
            if one.get("grippers"):
                step["gripper"] = one["grippers"][0]
            if one.get("thinking"):
                step["thinking"] = True
            out.append(step)
        return out[0] if isinstance(native, dict) else out


class Guarded(Kit):
    """Urdf_arm.py's, which the arms share since: with guards."""

    def action(self, native, state):
        """The policy's answer as your robot's: each step - every joint of the robot, and its grippers - as the arm's
        joints, in the order observation() took them, and its gripper; or as your motors, where your robot sends them.
        A list of steps, as the robot agents answer, comes back a list as long; one step, a dict, comes back as one."""
        steps = _steps(self, native)                  # each step checked, or an error saying why it is not this arm's
        motors = self.groups is not None and (state is None or isinstance(state, dict) and "motors" in state)
        if motors or self.guards:
            out = self._held_to(steps, state, motors)
        else:
            out = []
            for one in steps:
                step = {"joints": list(compress(one["joints"], self.own))}      # the arm's own, in their order
                if self.gripper is not None and one.get("grippers"):
                    step["gripper"] = one["grippers"][0]
                if one.get("thinking"):
                    step["thinking"] = True
                out.append(step)
        return out[0] if isinstance(native, dict) else out


class GuardedAgents(Kit):
    """Urdf_arm.py's, a word of its docstring apart."""

    def action(self, native, state):
        """The policy's answer as your robot's: each step - every joint of the robot, and its grippers - as the arm's
        joints, in the order observation() took them, and its gripper; or as your motors, where your robot sends them.
        A list of steps, as the robot-use agents answer, comes back a list as long; one step, a dict, comes back as
        one."""
        steps = _steps(self, native)                  # each step checked, or an error saying why it is not this arm's
        motors = self.groups is not None and (state is None or isinstance(state, dict) and "motors" in state)
        if motors or self.guards:
            out = self._held_to(steps, state, motors)
        else:
            out = []
            for one in steps:
                step = {"joints": list(compress(one["joints"], self.own))}      # the arm's own, in their order
                if self.gripper is not None and one.get("grippers"):
                    step["gripper"] = one["grippers"][0]
                if one.get("thinking"):
                    step["thinking"] = True
                out.append(step)
        return out[0] if isinstance(native, dict) else out


class AsAnswered(Kit):
    """Urdf_arm.py's, every number as the policy answered it: until sequence-ai 0.84.0."""

    def action(self, native, state):
        """The policy's answer as your robot's: each step - every joint of the robot, and its grippers - as the arm's
        joints, in the order observation() took them, and its gripper; or as your motors, where your robot sends them.
        A list of steps, as the robot-use agents answer, comes back a list as long; one step, a dict, comes back as
        one. Every number as the policy answered it."""
        steps = _steps(self, native)                  # each step checked, or an error saying why it is not this arm's
        motors = self.groups is not None and (state is None or isinstance(state, dict) and "motors" in state)
        out = []
        for i, one in enumerate(steps):
            if motors:
                q = self._wanted(one)
                self._finite(q, f"step {i + 1} of {len(steps)}")
                step = {"motors": self.to_motors(q)}
            else:
                step = {"joints": list(compress(one["joints"], self.own))}      # the arm's own, in their order
                if self.gripper is not None and one.get("grippers"):
                    step["gripper"] = one["grippers"][0]
            if one.get("thinking"):
                step["thinking"] = True
            out.append(step)
        return out[0] if isinstance(native, dict) else out


class Openarm(AsAnswered):
    """The OpenArm's own over its base's, version 1.0 and 2.0 alike: two grippers."""

    def action(self, native, state):
        """The policy's answer as your robot's: a robot-use agent's steps, or {"actions": rows of 16 numbers} - the left
        arm's joints in radians and its gripper's opening, then the right arm's -, each as your motors, or as joints and
        grippers where your robot sends those."""
        if isinstance(native, dict) and "actions" in native:
            native = [self.step(row) for row in native["actions"]]
        if not isinstance(state, dict) or state.get("motors") is not None or state.get("joints") is None:
            return super().action(native, None)
        steps = [{"joints": list(compress(one["joints"], self.own)),
                  **({"grippers": list(one["grippers"])} if one.get("grippers") else {}),
                  **({"thinking": True} if one.get("thinking") else {})} for one in urdf_arm._steps(self, native)]
        return steps[0] if isinstance(native, dict) else steps
