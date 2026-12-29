"""Describe the robot I/O a LeRobot recording declares, without opening any frames."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Mapping

ACTION_COLUMNS = ("action", "actions")
_CAMERA_PREFIX = "observation.images."
_CAMERA_ROLES = ("scene", "left_wrist", "right_wrist")
_CHANNELS = (1, 3, 4)
_SCENE_WORDS = {"scene", "fixed", "external", "exterior", "overhead"}
_IMAGE_DTYPES = ("image", "video")
_HAND_WORDS = {"wrist", "hand", "gripper"}
_JOINT_WORDS = {"joint", "waist", "shoulder", "elbow", "forearm", "wrist"}
_BODY_WORDS = {"base", "caster", "neck", "torso", "wheel", "leg"}
_UNKNOWN = {"", "none", "unknown", "unspecified"}
_STATE_COLUMNS = ("observation.state", "state")
_FRAME_COLUMNS = {"episode_index", "frame_index", "index", "task_index", "timestamp"}
_NUMERIC = re.compile(r"(?:(?:u?int|b?float)\d+|bool)")
_MAX_NUMBERED_AXES = 4096
_WRAP = {"turn", "from", "robot_from"}


def is_depth_video(feature: Mapping) -> bool:
    """The depth encoded in a LeRobot video cannot be used as an RGB observation."""
    if feature.get("dtype") != "video":
        return False
    metadata = (feature.get("info"), feature.get("video_info"))
    return any(isinstance(info, Mapping) and (
        info.get("is_depth_map") or info.get("video.is_depth_map") or str(info.get("video.pix_fmt")).startswith("gray1")
    ) for info in metadata)


def infer_robot_io(info: Mapping, *, cameras: Mapping[str, str] | None = None,
                   overrides: Mapping | None = None, capture: bytes | None = None) -> tuple[dict, list[dict]]:
    """Return the versioned contract and all unresolved inputs in a parsed meta/info.json.

    `cameras` maps explicit roles to source columns. `overrides` can give nested fields for `state` or
    `action` (feature, names, units, action mode or grippers), or explicit `arms`. The optional `capture`, the
    recording's meta/capture.json, or the meta/converted.json of one made of HDF5 files, gives the camera sizes
    before video padding. Unresolved entries have field, message and optional choices keys. Unnamed numeric vectors
    have positional names and `names_source` set to `numbered`. Optional physical interpretation stays unset where
    the recording gives no evidence.
    """
    if not isinstance(info, Mapping):
        raise ValueError("LeRobot meta/info.json must be a JSON object")
    overrides = overrides or {}
    unresolved: list[dict] = []
    features = info.get("features")
    if not isinstance(features, Mapping):
        _ask(unresolved, "features", "Provide the columns from the recording's meta/info.json.")
        features = {}
    fps = _fps(info.get("fps"))
    if fps is None:
        _ask(unresolved, "fps", "How many frames per second were recorded?")
    robot_type = _label(info.get("robot_type"))
    state = _vector("state", features, overrides.get("state") or {}, unresolved)
    action = _vector("action", features, overrides.get("action") or {}, unresolved)
    arms = _arms(state, action, overrides.get("arms"), unresolved)
    return {
        "version": 1,
        "robot_type": None if not robot_type or robot_type.lower() in _UNKNOWN else robot_type,
        "fps": fps,
        "task": {"key": "prompt"},
        "state": state,
        "action": action,
        "cameras": _cameras(features, cameras or {}, unresolved, _sent_as(capture)),
        "arms": arms,
    }, unresolved


def select_training_cameras(
    profile: Mapping, unresolved: list[dict], *, explicit: bool = False,
) -> tuple[dict, list[dict]]:
    """Keep the views with a usable training slot. An explicit choice may leave other views unused."""
    views = profile["cameras"]
    issues = list(unresolved)
    if explicit and not any(problem["field"].startswith("cameras.") for problem in issues):
        views = [view for view in views if view["role"] is not None]
    elif len(views) <= len(_CAMERA_ROLES):
        views = _placed(views)
    else:
        _ask(issues, "cameras", f"Choose up to {len(_CAMERA_ROLES)} views for the checkpoint to learn from.",
             [view["feature"] for view in views])
    keys = [view["key"] for view in views]
    if len(keys) != len(set(keys)) or {"state", "task", "prompt"}.intersection(keys):
        _ask(issues, "cameras.keys", "Give each camera a distinct name apart from state, task and prompt.")
    return {**profile, "cameras": views}, issues


def limit_training_cameras(views: list[dict], maximum: int) -> list[dict]:
    """At most `maximum` of them, in the recording's order: those in color first, then those whose role is theirs alone,
    then those on a hand, whichever arm's (a lone `wrist` has no role), and of equals the first by its column's name."""
    if len(views) <= maximum:
        return views
    roles = Counter(view["role"] for view in views if view["role"] is not None)
    ranked = sorted(range(len(views)), key=lambda at: (
        views[at]["shape"][2:] != [3], roles[views[at]["role"]] != 1,
        _HAND_WORDS.isdisjoint(_words(views[at]["key"])), views[at]["feature"]))
    return [views[at] for at in sorted(ranked[:maximum])]


def _placed(views: list[dict]) -> list[dict]:
    """Each view in a slot of its own: one on a wrist or a side by its name in that wrist's, another in the scene's.
    WHY no question: the robot sends its cameras by their own names, and the checkpoint is trained and served with the
    slots kept here, so a view in another slot than its name suggests is learned there, and never swapped."""
    free = [role for role in _CAMERA_ROLES if role not in {view["role"] for view in views}]
    slots = {}
    unplaced = [(_likely(view["key"]), view["feature"]) for view in views if view["role"] is None]
    for likely, feature in sorted(unplaced, key=lambda one: one[0] == "scene"):
        slots[feature] = likely if likely in free else free[0 if likely == "scene" else -1]
        free.remove(slots[feature])
    return [{**view, "role": slots.get(view["feature"], view["role"])} for view in views]


def _likely(key: str) -> str:
    words = set(_words(key))
    if "right" in words and "left" not in words:
        return "right_wrist"
    return "left_wrist" if words & {"left", *_HAND_WORDS} else "scene"


def _ask(unresolved: list[dict], field: str, message: str, choices: list[str] | None = None) -> None:
    unresolved.append({"field": field, "message": message, **({"choices": choices} if choices else {})})


def _fps(raw) -> float | None:
    if isinstance(raw, bool):
        return None
    try:
        fps = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return fps if math.isfinite(fps) and fps > 0 else None


def _label(raw) -> str | None:
    if isinstance(raw, str) and raw.isprintable() and raw.strip():
        return raw.strip()
    return None


def names_in(raw) -> list:
    """The names a recording gives the numbers of a column, in their order: a list, or lists of them, under what they are of
    ({"motors": [...]}) or in one more ([[...]]), or each with its place ({"joint_1": 0})."""
    if isinstance(raw, Mapping):
        if sorted(map(str, raw.values())) == sorted(map(str, range(len(raw)))):
            return sorted(raw, key=lambda name: int(raw[name]))
        groups = list(raw.values())
    else:
        groups = raw if isinstance(raw, (list, tuple)) else []
        if not any(isinstance(held, (list, tuple)) for held in groups):
            return list(groups)
    return [name for held in groups if isinstance(held, (list, tuple)) for name in held]


def _shape(feature: Mapping) -> list[int]:
    shape = feature.get("shape")
    if isinstance(shape, (list, tuple)) and shape and all(type(n) is int and n > 0 for n in shape):
        return list(shape)
    return []


def _frame_shape(feature: Mapping) -> list[int]:
    """A camera's [height, width, channels], in whichever order its recording lists them."""
    shape, names = _shape(feature), feature.get("names")
    if len(shape) != 3:
        return shape
    said = [str(name).lower().removesuffix("s") for name in names] if isinstance(names, (list, tuple)) else []
    order = [1, 2, 0] if shape[0] in _CHANNELS and shape[2] not in _CHANNELS else [0, 1, 2]
    if sorted(said) == ["channel", "height", "width"] and shape[said.index("channel")] in _CHANNELS:
        order = [said.index(side) for side in ("height", "width", "channel")]
    return [shape[at] for at in order]


def _sent_as(capture: bytes | None) -> Mapping:
    if not capture:
        return {}
    try:
        metadata = json.loads(capture)
    except (ValueError, RecursionError):
        return {}
    sent = metadata.get("sent_as") if isinstance(metadata, Mapping) else None
    return sent if isinstance(sent, Mapping) else {}


def _camera_shape(feature: Mapping, sent: object) -> list[int]:
    encoded = _frame_shape(feature)
    if feature.get("dtype") == "video" and isinstance(sent, Mapping):
        raw = _shape(sent)
        if len(raw) == 3 and raw[2] == 3:
            height, width, channels = raw
            if encoded == [height + height % 2, width + width % 2, channels]:
                return raw
    return encoded


def recorded_sizes(features: Mapping, capture: bytes | None) -> dict[str, tuple[int, int]]:
    """The (height, width) of the cameras whose video is padded, by column. `capture` is infer_robot_io's."""
    shapes = {name: _camera_shape(features[name], sent) for name, sent in _sent_as(capture).items() if name in features}
    return {name: (shape[0], shape[1]) for name, shape in shapes.items() if shape != _frame_shape(features[name])}


def _word_list(raw, width: int) -> list[str]:
    if not isinstance(raw, (list, tuple)) or len(raw) != width:
        return []
    return list(raw) if all(_label(name) for name in raw) else []


def _axes(raw, shape: list[int]) -> list[str]:
    if len(shape) != 1:
        return []
    names = _word_list(names_in(raw), shape[0])
    plain = [name.strip() for name in names]
    if len(set(plain)) != len(names) or all(name.isdecimal() for name in plain):
        return []
    return names


def _number_column(feature) -> bool:
    return isinstance(feature, Mapping) and bool(_NUMERIC.fullmatch(str(feature.get("dtype"))))


def _absent(raw) -> bool:
    return raw is None or isinstance(raw, (list, tuple, Mapping)) and not raw


def _vector(kind: str, features: Mapping, given: Mapping, unresolved: list[dict]) -> dict:
    key = "actions" if kind == "action" else "state"
    aliases = ACTION_COLUMNS if kind == "action" else _STATE_COLUMNS
    source = given.get("feature")
    eligible = _vector_features(kind, features)
    if source is None:
        defaults = [name for name in aliases if name in eligible]
        if len(defaults) == 1:
            source = defaults[0]
    if not isinstance(source, str) or source not in eligible:
        candidates = list(eligible)
        _ask(unresolved, f"{kind}.feature", f"Which numeric column holds the robot's {key}?" if candidates else
             f"This recording has no numeric column of the robot's {key}.", candidates)
        return {"key": key, "feature": None, "shape": [], "names": []}
    feature = eligible[source]
    shape = _shape(feature)
    width = shape[0] if len(shape) == 1 else 0
    raw_names = feature.get("names")
    unnamed = _absent(raw_names) or (width > 1 and isinstance(raw_names, (list, tuple)) and len(raw_names) == 1
                                    and _label(raw_names[0]) in (*aliases, source))
    declared = [] if unnamed else _axes(raw_names, shape)
    numbered = given.get("names_source") == "numbered"
    names = declared
    if "names" in given and (not numbered or unnamed or declared):
        names = _axes(given["names"], shape)
    if declared and names != declared:
        _ask(unresolved, f"{kind}.names", f"The axis order of {source} is {', '.join(declared)}.")
        names = declared
    if not width:
        _ask(unresolved, f"{kind}.shape", f"What is the vector shape of {source}?")
    elif unnamed and "names" not in given:
        if width > _MAX_NUMBERED_AXES:
            _ask(unresolved, f"{kind}.shape", f"{source} has more than {_MAX_NUMBERED_AXES} axes. "
                 "Give their names in the recording before training.")
        else:
            names = [f"axis_{index}" for index in range(1, width + 1)]
            numbered = True
    elif not names:
        _ask(unresolved, f"{kind}.names", f"What are the {width} axis names of {source}, in order?")
    out = {"key": key, "feature": source, "shape": shape, "names": names}
    if names and numbered:
        out["names_source"] = "numbered"
    raw_units = feature.get("units")
    known_units = _word_list([raw_units] * width if isinstance(raw_units, str) else raw_units, width)
    units = _word_list(given.get("units"), width) if "units" in given else known_units
    if known_units and known_units != units:
        _ask(unresolved, f"{kind}.units", f"The supplied units differ from {source}'s metadata.")
        units = known_units
    if units:
        out["units"] = units
    elif given.get("units") is not None:
        _ask(unresolved, f"{kind}.units", f"Give one unit per axis of {source}, in order.")
    wraps = feature.get("wraps")
    if wraps is not None and not _wraps(wraps, width):
        _ask(unresolved, f"{kind}.wraps", f"Give the wraps of {source} in meta/info.json as null or "
                                          "{turn, from, robot_from} for each axis, in order.")
    elif wraps is not None and any(wraps):
        out["wraps"] = [dict(axis) if axis else None for axis in wraps]
    if kind == "action":
        declared_mode = _label(feature.get("mode"))
        mode = _label(given.get("mode", declared_mode))
        if declared_mode and declared_mode.lower() not in _UNKNOWN and mode != declared_mode:
            _ask(unresolved, "action.mode", f"The supplied action mode differs from {source}'s metadata.")
            mode = declared_mode
        if mode and mode.lower() not in _UNKNOWN:
            out["mode"] = mode
        grippers = given.get("grippers", feature.get("grippers"))
        if grippers is not None:
            if _indices(grippers, width):
                out["grippers"] = list(grippers)
            elif "grippers" in given:
                _ask(unresolved, "action.grippers", "Which valid action axis indices control grippers?")
        elif marked := [i for i, name in enumerate(names) if "gripper" in _words(name)]:
            out["grippers"] = marked
    return out


def _observations(features: Mapping) -> dict:

    named = {name: feature for name, feature in features.items() if name.startswith("observation.")}
    return named or {name: feature for name, feature in features.items() if not name.startswith("next.")
                     and name not in _FRAME_COLUMNS and name not in ACTION_COLUMNS}


def _vector_features(kind: str, features: Mapping) -> dict:
    choices = features if kind == "action" else _observations(features)
    return {name: feature for name, feature in choices.items() if _number_column(feature)
            and (kind == "state" or name in ACTION_COLUMNS)}


def _words(name: str) -> list[str]:
    return re.findall(r"[a-z]+|[0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower())


def _camera_role(name: str, feature: Mapping) -> str | None:
    role = feature.get("role")
    if isinstance(role, str) and role in _CAMERA_ROLES:
        return role
    words = _words(name.removeprefix(_CAMERA_PREFIX))
    wrist = words.index("wrist") if "wrist" in words else 0
    if wrist and words[wrist - 1] in ("left", "right"):
        return words[wrist - 1] + "_wrist"
    if "wrist" not in words and _SCENE_WORDS.intersection(words):
        return "scene"
    return None


def _cameras(features: Mapping, chosen: Mapping[str, str], unresolved: list[dict], sent: Mapping) -> list[dict]:
    visual = {name: feature for name, feature in _observations(features).items()
              if isinstance(feature, Mapping) and feature.get("dtype") in _IMAGE_DTYPES
              and not is_depth_video(feature)}
    assigned = {}
    for role, source in chosen.items():
        if (role not in _CAMERA_ROLES or not isinstance(source, str) or source not in visual
                or list(chosen.values()).count(source) != 1):
            _ask(unresolved, f"cameras.{role}", "Choose a distinct camera column for this role.", list(visual))
            continue
        assigned[source] = role

    by_role = {name: _camera_role(name, feature) for name, feature in visual.items()}
    counts = Counter(by_role.values())
    out = []
    for name, feature in visual.items():
        role, shape = by_role[name], _camera_shape(feature, sent.get(name))
        if not shape:
            _ask(unresolved, f"cameras.{name}.shape", f"What is the frame shape of {name}?")

        if role in chosen or counts[role] != 1:
            role = None
        out.append({"key": name.removeprefix(_CAMERA_PREFIX), "feature": name, "role": assigned.get(name, role),
                    "shape": shape})
    return out


def _wraps(raw, width: int) -> bool:
    """Whether `raw` says of each axis null, or of one that its robot counts within one turn and starts over: how long
    the turn is, and the least number of the one it is counted in, by the recording (from) and by the robot
    (robot_from). What is read of the robot is to be put in the recording's turn, and what it is sent in the robot's."""
    if not isinstance(raw, (list, tuple)) or len(raw) != width:
        return False
    said = [axis for axis in raw if axis is not None]
    return all(isinstance(axis, Mapping) and axis.keys() == _WRAP
               and all(type(n) in (int, float) and abs(n) < 1e300 for n in axis.values()) and axis["turn"] > 0
               for axis in said)


def _indices(raw, width: int) -> bool:
    if not isinstance(raw, (list, tuple)):
        return False
    return all(type(index) is int and 0 <= index < width for index in raw) and len(set(raw)) == len(raw)


def _axis_groups(names: list[str]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        words = _words(name)
        sides = {"left", "right"}.intersection(words)
        if (_BODY_WORDS.intersection(words) or len(sides) > 1
                or not (sides or _JOINT_WORDS.intersection(words) or "gripper" in words)):
            continue
        numbered = re.search(r"(?:^|[^a-z0-9])arm[ _.\-]*(\d+)(?![a-z0-9])", name.lower())
        group = next(iter(sides), None) or (f"arm_{numbered[1]}" if numbered else "arm")
        groups.setdefault(group, []).append(index)
    return groups


def _explicit_arms(arms, state: dict, action: dict) -> list[dict] | None:
    if not isinstance(arms, list):
        return None
    widths = {lane: spec["shape"][0] if len(spec["shape"]) == 1 else 0
              for lane, spec in (("state", state), ("action", action))}
    seen: dict[str, set] = {"name": set(), "state": set(), "action": set()}
    out = []
    for arm in arms:
        name = _label(arm.get("name")) if isinstance(arm, Mapping) else None
        if not name or name in seen["name"]:
            return None
        for lane, width in widths.items():
            indices = arm.get(lane)
            if not _indices(indices, width) or seen[lane].intersection(indices):
                return None
            seen[lane].update(indices)
        seen["name"].add(name)
        out.append({"name": name, "state": list(arm["state"]), "action": list(arm["action"])})
    return out


def _arms(state: dict, action: dict, given, unresolved: list[dict]) -> list[dict] | None:
    if given is not None:
        arms = _explicit_arms(given, state, action)
        if arms is None:
            _ask(unresolved, "arms", "Provide distinct arm names and valid, non-overlapping axis groups.")
        return arms

    if any(vector.get("names_source") == "numbered" for vector in (state, action)):
        return None
    states, actions = _axis_groups(state["names"]), _axis_groups(action["names"])
    if not actions or states.keys() != actions.keys() or ("arm" in actions and len(actions) != 1):
        return None
    if any(not any(_JOINT_WORDS.intersection(_words(action["names"][index])) for index in indices)
           for indices in actions.values()):
        return None
    return [{"name": group, "state": states[group], "action": indices} for group, indices in actions.items()]
