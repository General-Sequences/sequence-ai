# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
The arms LIBERO's scenes run with here: Panda, LIBERO's own, and five of robosuite's single arms - UR5e, Kinova3, IIWA,
Sawyer and Jaco - each started where Panda starts.

In one sentence: register() makes the robot classes each arm needs in each scene, Mounted<arm>_<scene> and
OnTheGround<arm>_<scene>, since LIBERO's scenes ask for one of the two by name (a table's pedestal, or the floor) and
LIBERO defines them for Panda alone; each is robosuite's own model of the arm, its base where Panda's stands but moved
by SHIFT where Panda's place leaves the arm short, started at START, the joints that put its grip site where Panda's
starts → an engine builds the scene with robots=[robot_name(arm, scene)] and reads, in Panda's scene, where each
recorded start (LIBERO's init states, recorded with Panda) puts Panda's grip site (grip_poses()) → at each reset the arm
goes from START to that pose (place()), and the recorded start's objects and articulated parts are moved into the arm's
scene joint by joint, by name (moved()) → the observation says how far the arm's gripper is open (opening()).

WHY by name: an init state is the whole simulation state, flattened in the order its scene compiles - Panda's joints
first, then the objects'. The same scene with another arm holds the same objects after other joints, so the numbers
copied as they are land on the wrong joints, and where the two lengths happen to agree (Sawyer, seven joints and two
fingers as Panda has) nothing fails and the arm takes Panda's values. moved() finds every object's and every
articulated part's joint by name in both scenes, and a name, a kind or a length that does not agree raises.
WHY each arm's own start: robosuite starts each arm in a pose made for robosuite's own tasks, and in LIBERO's scenes
those point elsewhere (an arm upright, or turned aside). Each recorded start holds Panda a little apart from its
START, a centimetre or two; the arm goes where Panda is in that start, pointing as Panda points, so the cameras see
the gripper where they saw Panda's and the policy's first move is from there.
WHY a class a scene: robosuite builds the robot again at each hard reset, from its class alone, so the class holds
the scene's place and start; a start set on the robot after building it is gone at the next reset.
WHY a shifted base: in some scenes an arm's reach falls short of objects the task names; its base moves nearer the
table, never so near that it touches the table, or higher, by what reached the most of them.

The tables are the five scenes of LIBERO's four suites, measured in LIBERO itself: the ones GS's LIBERO benchmarks run.
"""
from __future__ import annotations

NATIVE = "Panda"
ARMS = (NATIVE, "UR5e", "Kinova3", "IIWA", "Sawyer", "Jaco")       # robosuite's single arms LIBERO's scenes take
# Each of robosuite's arms by its arm card's id, the name a policy declares it by (@seq.policy(arm=...)) and an eval
# runs it with (--arm): the card whose model file is robosuite's own robot.xml for it - IIWA's, robots/iiwa/robot.xml,
# kuka-iiwa7's; XArm7's of robosuite 1.5, which LIBERO's 1.4.1 has not. The one table of them, seq.arm.ROBOSUITE too.
ROBOSUITE = {"franka-panda": "Panda", "ur5e": "UR5e", "kinova3": "Kinova3", "kuka-iiwa7": "IIWA", "sawyer": "Sawyer",
             "jaco": "Jaco", "xarm7": "XArm7"}
CARDS = {robot: card for card, robot in ROBOSUITE.items() if robot in ARMS}     # LIBERO's six, by their robosuite names
ROBOTS = {card: robot for robot, card in CARDS.items()}            # the other way: each card's id, its robosuite arm

# SCENES: the scene each LIBERO problem (a BDDL's problem_name) is set in. PLACES: each scene by the key LIBERO looks
# the robot's base place up by. SHIFT: how far each arm's base stands from Panda's in each (metres: x toward the table,
# y, z up). START: each arm's joints at the start of an episode in each - its grip site where Panda's starts, pointing
# as Panda's points. GRIPPERS: each gripper's joints open (40 steps of -1) and closed on nothing (60 steps of +1).
SCENES = {
    "libero_tabletop_manipulation": "tabletop",
    "libero_kitchen_tabletop_manipulation": "kitchen",
    "libero_study_tabletop_manipulation": "study",
    "libero_floor_manipulation": "floor",
    "libero_living_room_tabletop_manipulation": "living_room",
}
PLACES = {
    "table": "tabletop",
    "kitchen_table": "kitchen",
    "study_table": "study",
    "empty": "floor",
    "living_room_table": "living_room",
}
SHIFT = {
    "UR5e": {"tabletop": (0.0, 0.0, 0.0), "kitchen": (0.0, 0.0, 0.0), "study": (0.0, 0.0, 0.0),
             "floor": (0.0, 0.0, 0.0), "living_room": (0.0, 0.0, 0.0)},
    "Kinova3": {"tabletop": (0.06, 0.0, 0.2), "kitchen": (0.05, 0.0, 0.0), "study": (0.0, 0.0, 0.0),
                "floor": (0.0, 0.0, 0.0), "living_room": (0.0, 0.0, 0.0)},
    "IIWA": {"tabletop": (0.05, 0.0, 0.25), "kitchen": (0.0, 0.0, 0.0), "study": (0.0, 0.0, 0.0),
             "floor": (0.0, 0.0, 0.0), "living_room": (-0.05, 0.0, 0.0)},
    "Sawyer": {"tabletop": (0.0, 0.0, 0.0), "kitchen": (0.0, 0.0, 0.0), "study": (0.0, 0.0, 0.0),
               "floor": (0.0, 0.0, 0.0), "living_room": (0.0, 0.0, 0.0)},
    "Jaco": {"tabletop": (0.06, 0.0, 0.15), "kitchen": (0.05, 0.0, 0.0), "study": (0.0, 0.0, 0.0),
             "floor": (0.0, 0.0, 0.0), "living_room": (0.0, 0.0, 0.0)},
}
START = {
    "UR5e": {
        "tabletop": (-0.2921, -1.6618, 1.8594, -1.714, -1.5872, -1.863),
        "kitchen": (-0.2921, -1.6618, 1.8594, -1.714, -1.5872, -1.863),
        "study": (-0.2921, -1.6618, 1.8594, -1.714, -1.5872, -1.863),
        "floor": (-0.2921, -1.6618, 1.8594, -1.714, -1.5872, -1.863),
        "living_room": (-0.2921, -1.6618, 1.8594, -1.714, -1.5872, -1.863),
    },
    "Kinova3": {
        "tabletop": (-0.0624, 0.5822, 0.0024, 1.96, -0.0078, 0.6561, -1.6244),
        "kitchen": (-0.0648, 0.2997, 0.0074, 1.6291, -0.0057, 1.2695, -1.6262),
        "study": (-0.0612, 0.4125, 0.0123, 1.4608, -0.008, 1.3251, -1.6179),
        "floor": (-0.0612, 0.4125, 0.0123, 1.4608, -0.008, 1.3251, -1.6179),
        "living_room": (-0.0612, 0.4125, 0.0123, 1.4608, -0.008, 1.3251, -1.6179),
    },
    "IIWA": {
        "tabletop": (-0.0001, 0.5456, 0.0001, -2.0349, -0.0001, 0.6179, -0.0004),
        "kitchen": (-0.0001, 0.2374, 0.0001, -1.6791, 0.0, 1.2819, -0.0005),
        "study": (-0.0001, 0.2374, 0.0001, -1.6791, 0.0, 1.2819, -0.0005),
        "floor": (-0.0001, 0.2374, 0.0001, -1.6791, 0.0, 1.2819, -0.0005),
        "living_room": (-0.0001, 0.3559, 0.0001, -1.524, 0.0, 1.3185, -0.0005),
    },
    "Sawyer": {
        "tabletop": (-0.2228, -1.4623, -0.1614, 2.0189, -0.0044, 1.0683, -1.7783),
        "kitchen": (-0.2228, -1.4623, -0.1614, 2.0189, -0.0044, 1.0683, -1.7783),
        "study": (-0.2228, -1.4623, -0.1614, 2.0189, -0.0044, 1.0683, -1.7783),
        "floor": (-0.2228, -1.4623, -0.1614, 2.0189, -0.0044, 1.0683, -1.7783),
        "living_room": (-0.2228, -1.4623, -0.1614, 2.0189, -0.0044, 1.0683, -1.7783),
    },
    "Jaco": {
        "tabletop": (3.1865, 3.6703, -0.0289, 1.2299, 0.0228, 3.8999, 3.1445),
        "kitchen": (3.1902, 3.4679, -0.0339, 1.4941, 0.0125, 4.3664, 3.1537),
        "study": (3.184, 3.5816, -0.0324, 1.6678, 0.0151, 4.4265, 3.1501),
        "floor": (3.184, 3.5816, -0.0324, 1.6678, 0.0151, 4.4265, 3.1501),
        "living_room": (3.184, 3.5816, -0.0324, 1.6678, 0.0151, 4.4265, 3.1501),
    },
}
GRIPPERS = {
    "PandaGripper": (
        (0.0397, -0.0397),
        (0.0005, -0.0005),
    ),
    "Robotiq85Gripper": (
        (-0.0276, -0.2757, -0.2015, -0.0276, -0.2759, -0.2016),
        (0.5027, -0.2267, 0.2565, 0.5005, -0.237, 0.2587),
    ),
    "Robotiq140Gripper": (
        (0.0136, 0.0691, 0.0639, -0.0114, 0.0367, 0.0671),
        (0.4917, 0.3163, -0.3536, -0.4724, 0.0306, -0.3038),
    ),
    "RethinkGripper": (
        (0.0112, -0.0112),
        (-0.0118, 0.0118),
    ),
    "JacoThreeFingerGripper": (
        (1.5098, 0.9262, 1.5098, 0.9262, 1.5098, 0.9262),
        (0.0078, -0.7682, 0.0075, -0.7636, 0.0011, -0.5428),
    ),
}

_ROBOT = ("robot0_", "gripper0_", "mount0_")           # what belongs to the robot in a scene's names
PANDA_JOINTS = 7                                       # Panda's arm joints, a random draw each at a reset (_single_arm)


def scene_of(problem: str) -> str:
    """The scene a BDDL's problem names (`problem_name` of LIBERO's get_problem_info)."""
    try:
        return SCENES[problem.lower()]
    except KeyError:
        raise ValueError(f"{problem}: not one of the scenes of LIBERO's four suites ({', '.join(SCENES)})") from None


def robot_name(arm: str, scene: str) -> str:
    """The robot an engine hands LIBERO for `arm` in `scene` (robots=[...]): LIBERO puts "Mounted" or "OnTheGround"
    before it, and register() made both classes, each holding the scene's base place and start."""
    return f"{arm}_{scene}"


class _Places(dict):
    """A robot class's base place in its one scene, by LIBERO's key; another key says so rather than a bare KeyError."""

    def __init__(self, name: str, places: dict) -> None:
        super().__init__(places)
        self.name = name

    def __missing__(self, key):
        raise KeyError(f"{self.name} stands in its own scene alone, not at LIBERO's {key!r}")


def _shifted(place, shift: tuple):
    """Panda's place (a point, or a point of the table's length) moved by `shift` (x, y, z)."""
    if callable(place):
        return lambda length, place=place: tuple(a + b for a, b in zip(place(length), shift))
    return tuple(a + b for a, b in zip(place, shift))


def _robot_class(arm: str, scene: str, kind: str, panda):
    """<kind><arm>_<scene>: robosuite's model of the arm, with Panda's pedestal or none, placed as Panda is in the scene
    but by SHIFT, and started at START - robosuite builds the robot again at every hard reset, from this class."""
    import robosuite.models.robots as models

    name = f"{kind}{robot_name(arm, scene)}"
    places = _Places(name, {key: _shifted(place, SHIFT[arm][scene])
                            for key, place in panda.base_xpos_offset.fget(None).items() if PLACES.get(key) == scene})
    attrs = {"base_xpos_offset": property(lambda self: places),
             "default_mount": property(lambda self: panda.default_mount.fget(None)),
             "top_offset": property(lambda self: panda.top_offset.fget(None)),
             "_horizontal_radius": property(lambda self: panda._horizontal_radius.fget(None)),
             "init_qpos": property(lambda self: __import__("numpy").array(START[arm][scene]))}
    return type(name, (getattr(models, arm),), attrs)


def _single_arm():
    """robosuite's SingleArm, its reset drawing from numpy's random stream as Panda's does. At each reset robosuite
    draws a start's noise, a number a joint (none of it used: LIBERO asks for none), before LIBERO places the scene's
    fixtures from the same stream; an arm of fewer joints than Panda draws the rest, so a seed places the fixtures for
    it where it places them for Panda."""
    import numpy as np
    from robosuite.robots.single_arm import SingleArm

    class SingleArmDrawingAsPanda(SingleArm):
        def reset(self, deterministic=False):
            super().reset(deterministic)
            more = PANDA_JOINTS - len(self.init_qpos)
            if not deterministic and more > 0:
                if self.initialization_noise["type"] == "gaussian":
                    np.random.randn(more)
                else:
                    np.random.uniform(-1.0, 1.0, more)

    return SingleArmDrawingAsPanda


def register() -> None:
    """Mounted<arm>_<scene> and OnTheGround<arm>_<scene> for every arm of ARMS but Panda in each scene of SCENES, where
    robosuite looks robots up: its model registry (by class name, as each class is made) and ROBOT_CLASS_MAPPING.
    Again is nothing."""
    from libero.libero.envs.robots import MountedPanda, OnTheGroundPanda
    from robosuite.robots import ROBOT_CLASS_MAPPING

    robot = _single_arm()
    for arm in ARMS[1:]:
        for scene in SCENES.values():
            for kind, panda in (("Mounted", MountedPanda), ("OnTheGround", OnTheGroundPanda)):
                name = f"{kind}{robot_name(arm, scene)}"
                if name not in ROBOT_CLASS_MAPPING:
                    _robot_class(arm, scene, kind, panda)
                    ROBOT_CLASS_MAPPING[name] = robot


def joints(model) -> dict:
    """{name: (kind, qpos address, qpos size, dof address, dof size)} of every joint of a compiled scene that is not
    the robot's - the objects' and the articulated parts' - with "nq" and "nv", the scene's sizes."""
    sizes = {0: (7, 6), 1: (4, 3), 2: (1, 1), 3: (1, 1)}         # free, ball, slide, hinge
    kinds = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}
    out = {"nq": int(model.nq), "nv": int(model.nv)}
    for j in range(model.njnt):
        name = model.joint_id2name(j)
        if not name or name.startswith(_ROBOT):
            continue
        t = int(model.jnt_type[j])
        out[name] = (kinds[t], int(model.jnt_qposadr[j]), sizes[t][0], int(model.jnt_dofadr[j]), sizes[t][1])
    return out


def moved(init_state, panda: dict, arm_state, arm: dict):
    """A recorded start (flattened in Panda's scene: time, qpos, qvel) as the same start in the arm's scene: each
    object's and articulated part's qpos and qvel, by name, over `arm_state` (the arm's scene after its reset, the arm
    at its start), and the recorded time. ValueError where the two scenes do not hold the same joints, or a state is
    not the length its scene's sizes make."""
    import numpy as np

    init_state, out = np.asarray(init_state, dtype=float), np.array(arm_state, dtype=float)
    for state, layout, what in ((init_state, panda, "the recorded start"), (out, arm, "the arm's scene")):
        if len(state) != 1 + layout["nq"] + layout["nv"]:
            raise ValueError(f"{what} is {len(state)} long, its scene holds 1 + {layout['nq']} + {layout['nv']}")
    names = lambda layout: {k for k in layout if k not in ("nq", "nv")}            # noqa: E731
    if names(panda) != names(arm):
        raise ValueError(f"the two scenes' objects differ: only in Panda's {sorted(names(panda) - names(arm))}, "
                         f"only in the arm's {sorted(names(arm) - names(panda))}")
    pq, aq = 1, 1                                                # qpos follows the time
    pv, av = 1 + panda["nq"], 1 + arm["nq"]                      # qvel follows qpos
    for name in sorted(names(panda)):
        kind, qa, qn, da, dn = panda[name]
        akind, aqa, aqn, ada, adn = arm[name]
        if (kind, qn, dn) != (akind, aqn, adn):
            raise ValueError(f"joint {name}: {kind} of {qn}/{dn} in Panda's scene, {akind} of {aqn}/{adn} in the arm's")
        out[aq + aqa:aq + aqa + qn] = init_state[pq + qa:pq + qa + qn]
        out[av + ada:av + ada + dn] = init_state[pv + da:pv + da + dn]
    out[0] = init_state[0]
    return out


def opening(gripper: str, qpos) -> float:
    """How far a gripper is open: its joints projected on the line from closed (0) to open (1), held to [0, 1]."""
    import numpy as np

    opened, closed = (np.asarray(v, dtype=float) for v in GRIPPERS[gripper])
    span = opened - closed
    f = float(np.dot(np.asarray(qpos, dtype=float) - closed, span) / np.dot(span, span))
    return min(1.0, max(0.0, f))


def arm_joints(env) -> tuple:
    """The arm's joints in a LIBERO scene (`env`, LIBERO's ControlEnv): their qpos and dof addresses, their lower and
    upper limits - a joint MuJoCo marks unlimited is left free, its range reading [0, 0] - and its grip site's id."""
    import mujoco
    import numpy as np

    robot, m = env.env.robots[0], env.sim.model._model
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in robot.robot_joints]
    limited = np.array([bool(m.jnt_limited[i]) for i in ids])
    lo = np.where(limited, [m.jnt_range[i][0] for i in ids], -np.inf)
    hi = np.where(limited, [m.jnt_range[i][1] for i in ids], np.inf)
    return (np.array([m.jnt_qposadr[i] for i in ids]), np.array([m.jnt_dofadr[i] for i in ids]), lo, hi,
            robot.eef_site_id)


def _axis_angle(R):
    """A rotation matrix as its axis times its angle."""
    import numpy as np

    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)
    if a < 1e-9:
        return np.zeros(3)
    return a * v / s if s > 1e-9 else a * np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))


def ik(model, data, arm: tuple, goal_pos, goal_rot, q0, turn: str = "all", iters: int = 400) -> tuple:
    """Damped least squares on the arm's joints (`arm`, as arm_joints gives them): the angles that put its grip site at
    goal_pos, from q0, within the joints' limits, turned as `turn` says - "all": as goal_rot; "down": its z axis along
    goal_rot's, its turn about it free; "none": any way. (q, position error in m, orientation error), the last the
    rotation left in rad for "all", the sine between the z axes for "down", 0 for "none". It moves the arm in `data`,
    its kinematics alone."""
    import mujoco
    import numpy as np

    qadr, dadr, lo, hi, site = arm
    q = np.clip(q0, lo, hi)
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def error():
        p, R = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
        if turn == "none":
            return goal_pos - p, np.zeros(3)
        return goal_pos - p, np.cross(R[:, 2], goal_rot[:, 2]) if turn == "down" else _axis_angle(goal_rot @ R.T)

    for _ in range(iters):
        data.qpos[qadr] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        ep, er = error()
        if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
            break
        mujoco.mj_jacSite(model, data, jp, jr, site)
        J, e = (jp[:, dadr], ep) if turn == "none" else (np.vstack([jp[:, dadr], 0.5 * jr[:, dadr]]),
                                                         np.concatenate([ep, 0.5 * er]))
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(len(e)), e)
        n = np.linalg.norm(dq)
        q = np.clip(q + (dq * 0.2 / n if n > 0.2 else dq), lo, hi)
    data.qpos[qadr] = q
    mujoco.mj_kinematics(model, data)
    ep, er = error()
    return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er))


def grip_poses(env, init_states) -> list:
    """Where each recorded start holds Panda's gripper - its grip site's position and rotation matrix, and how far it is
    open (opening()) - read in Panda's scene `env` (LIBERO's ControlEnv for the task, with Panda): LIBERO records
    Panda's joints in each start too."""
    import numpy as np

    sim, robot = env.sim, env.env.robots[0]
    site, fingers = robot.eef_site_id, robot._ref_gripper_joint_pos_indexes
    out = []
    for state in init_states:
        sim.set_state_from_flattened(np.asarray(state, dtype=float))
        sim.forward()
        out.append((sim.data.site_xpos[site].copy(), sim.data.site_xmat[site].reshape(3, 3).copy(),
                    opening(type(robot.gripper).__name__, sim.data.qpos[fingers])))
    return out


def place(env, pos, rot, opened: float) -> None:
    """The arm in `env` (LIBERO's env just reset, the arm at its scene's START) moved to where Panda's gripper is in
    the recorded start: the joints that put its grip site at `pos` turned as `rot`, and its gripper as far open as
    `opened`, between its own ends (GRIPPERS). ValueError when the grip site cannot get within 5 mm and 0.01 rad: a
    joint at its limit can hold it a few millimetres short, less than the settle steps then move it."""
    import mujoco
    import numpy as np

    m, d = env.sim.model._model, env.sim.data._data
    robot = env.env.robots[0]
    arm = arm_joints(env)
    _q, ep, er = ik(m, d, arm, pos, rot, d.qpos[arm[0]].copy())
    if ep > 5e-3 or er > 1e-2:
        raise ValueError(f"{robot.name} cannot start where Panda's grip site starts in this recorded start: "
                         f"{ep * 1000:.1f} mm and {er:.3f} rad short of it")
    ends, closed = (np.asarray(v, dtype=float) for v in GRIPPERS[type(robot.gripper).__name__])
    d.qpos[robot._ref_gripper_joint_pos_indexes] = closed + opened * (ends - closed)
    mujoco.mj_forward(m, d)
