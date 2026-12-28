"""
robot_description's `shapes`: the shape of each link of a robot, read from the meshes beside its URDF - which mesh
stands for a link, where its file is looked for, what of an STL or an OBJ is read, and what is left out without a word,
as a robot starts with or without them.

    python -m pytest -q tests/arms/test_shapes.py
"""
from __future__ import annotations

import itertools
import json
import os
import pathlib
import struct
import subprocess
import sys
import warnings

import pytest

# the arm checks need sequence_ai.base, which needs Python 3.10 or later
pytest.importorskip("sequence_ai.base")
np = pytest.importorskip("numpy")

import seq  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
# A box's corners by their numbers (4x + 2y + z), and its faces by its corners, two triangles a face
FACES = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
         (1, 5, 7), (1, 7, 3)]


def box(x: float, y: float, z: float, at=(0.0, 0.0, 0.0)) -> "np.ndarray":
    """The triangles (12 x 3 x 3) of a box with one corner at `at`."""
    corners = np.array(list(itertools.product((0.0, x), (0.0, y), (0.0, z)))) + at
    return corners[np.array(FACES)]


def half_mm(triangles) -> list:
    """The corners of triangles as `shapes` writes them, sorted: whole half millimetres."""
    return sorted({tuple(int(v) for v in row) for row in np.round(np.reshape(triangles, (-1, 3)) / 0.0005)})


def binary_stl(triangles, header: bytes = b"") -> bytes:
    rows = b"".join(struct.pack("<12fH", 0, 0, 0, *np.ravel(t), 0) for t in triangles)
    return header.ljust(80, b"\0") + struct.pack("<I", len(triangles)) + rows


def text_stl(triangles) -> bytes:
    facets = "".join("  facet normal 0 0 0\n    outer loop\n"
                     + "".join("      vertex {:.6e} {:.6e} {:.6e}\n".format(*v) for v in t)
                     + "    endloop\n  endfacet\n" for t in triangles)
    return f"solid vertex 1 2 3 is its name\n{facets}endsolid\n".encode()


def obj(triangles) -> bytes:
    points = np.reshape(triangles, (-1, 3))
    lines = ["# vertices", "mtllib link.mtl", "o link", *("v {:.6f} {:.6f} {:.6f}".format(*p) for p in points),
             "vt 9 9", "vn 9 9 9", "usemtl grey",
             *(f"f {i}/1/1 {i + 1}/1/1 {i + 2}/1/1" for i in range(1, len(points), 3))]
    return ("\n".join(lines) + "\n").encode()


MESH = '<geometry><mesh filename="{}"/></geometry>'


def urdf(links: dict) -> str:
    """A robot of `links`, each {its name: what its element holds}, hanging in a row by fixed joints."""
    names = list(links)
    joints = "".join(f'<joint name="{b}_joint" type="fixed"><parent link="{a}"/><child link="{b}"/></joint>'
                     for a, b in zip(names, names[1:]))
    said = "".join(f'<link name="{name}">{held}</link>' for name, held in links.items())
    return f'<robot name="r">{said}{joints}</robot>'


def robot(folder: pathlib.Path, links: dict, files: dict) -> pathlib.Path:
    """robot.urdf of `links` in `folder`, with `files` ({path: bytes}) beside it: the URDF's path."""
    for name, data in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(data)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "robot.urdf").write_text(urdf(links))
    return folder / "robot.urdf"


def shapes(path: pathlib.Path) -> dict:
    """What robot_description says of the links' shapes, each piece as its points sorted: {} where it says nothing.
    Nothing is raised or warned of on the way, and the same is said, whatever a program has numpy do with a number that
    is none or past any."""
    from sequence_ai.arms import shapes as reader

    each = []
    for numbers in ("raise", "warn"):
        reader._piece.cache_clear()
        with warnings.catch_warnings(record=True) as warned, np.errstate(all=numbers):
            warnings.simplefilter("always")
            each.append(seq.robot_description(path))
        assert not warned, [str(w.message) for w in warned]
    said, again = each
    assert said == again
    if "shapes" not in said:
        return {}
    assert isinstance(said["shapes"], str)
    links = json.loads(said["shapes"])
    assert links and all(links.values()) and all(piece and len(piece) % 3 == 0 for p in links.values() for piece in p)
    assert all(type(v) is int for pieces in links.values() for piece in pieces for v in piece)
    return {link: [sorted(zip(*[iter(piece)] * 3)) for piece in pieces] for link, pieces in links.items()}


def test_a_link_is_its_collision_mesh_in_its_own_frame(tmp_path):
    """The mesh's numbers times the `scale` the URDF gives it, turned and moved by its <origin>: half millimetres in the
    link's frame."""
    path = robot(tmp_path, {"base": "", "upper": """<collision>
        <origin xyz="0.01 0.02 0.03" rpy="0 0 1.5707963267948966"/>
        <geometry><mesh filename="meshes/upper.stl" scale="0.1 0.05 -0.02"/></geometry></collision>"""},
                 {"meshes/upper.stl": binary_stl(box(1, 3, 2))})
    # 0.1 x 0.15 x -0.04 m; a quarter turn about z takes x to y and y to -x
    assert shapes(path) == {"upper": [sorted(itertools.product((20, -280), (40, 240), (60, -20)))]}


def test_a_link_has_a_piece_for_each_collision_mesh_and_none_for_a_drawn_box(tmp_path):
    drawn = ['<geometry><box size="1 1 1"/></geometry>', '<geometry><cylinder radius="1" length="1"/></geometry>',
             '<geometry><sphere radius="1"/></geometry>']
    held = [MESH.format("a.stl"), *drawn, MESH.format("b.obj")]
    path = robot(tmp_path, {"base": "".join(f"<collision>{g}</collision>" for g in held)},
                 {"a.stl": binary_stl(box(0.1, 0.1, 0.1)), "b.obj": obj(box(0.2, 0.1, 0.1, at=(0.1, 0, 0)))})
    assert shapes(path) == {"base": [half_mm(box(0.1, 0.1, 0.1)), half_mm(box(0.2, 0.1, 0.1, at=(0.1, 0, 0)))]}


def test_a_link_with_no_collision_mesh_is_the_meshes_it_is_seen_by(tmp_path):
    """Its collision shapes drawn as boxes, or none given; one with a collision mesh is that alone."""
    seen = f"""<visual>{MESH.format('seen.obj')}<material name="grey"/></visual>"""
    touched = f"<collision>{MESH.format('touched.stl')}</collision>"
    path = robot(tmp_path, {"bare": seen * 2, "drawn": seen + '<collision><geometry><box size="1 1 1"/></geometry>'
                                                              '</collision>', "both": seen + touched},
                 {"seen.obj": obj(box(0.2, 0.2, 0.2)), "touched.stl": binary_stl(box(0.1, 0.1, 0.1))})
    seen_box = half_mm(box(0.2, 0.2, 0.2))
    assert shapes(path) == {"bare": [seen_box, seen_box], "drawn": [seen_box], "both": [half_mm(box(0.1, 0.1, 0.1))]}


def test_a_link_no_mesh_stands_for_is_not_said_and_a_robot_of_none_has_no_shapes(tmp_path):
    links = {"base": "", "drawn": '<visual><geometry><box size="1 1 1"/></geometry></visual>'}
    assert "shapes" not in seq.robot_description(robot(tmp_path / "none", links, {}))
    links["seen"] = f"<visual>{MESH.format('seen.stl')}</visual>"
    assert list(shapes(robot(tmp_path / "one", links, {"seen.stl": binary_stl(box(0.1, 0.1, 0.1))}))) == ["seen"]


def test_shapes_are_json_text_long_enough_to_go_once_an_episode(tmp_path):
    """The JSON of the pieces and nothing but spaces after it: a shorter text would go up again with every frame."""
    from sequence_ai._core import blocks

    path = robot(tmp_path, {"link": f"<collision>{MESH.format('link.stl')}</collision>"}, {"link.stl": binary_stl(BOX)})
    said = seq.robot_description(path)["shapes"]
    piece = [v for corner in half_mm(BOX) for v in corner]
    assert said.rstrip(" ") == json.dumps({"link": [piece]}, separators=(",", ":"))
    assert len(said) == blocks.MIN_BLOCK_BYTES and blocks.cut(said) == [said.encode()]


def test_shapes_come_after_the_effectors_and_change_neither_version_nor_anything_else(tmp_path):
    links = {"base": f"<visual>{MESH.format('base.stl')}</visual>", "tip": ""}
    path = robot(tmp_path, links, {})
    camera = {"size": [640, 480], "intrinsics": {"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0},
              "mount": {"link": "base", "pos": [0, 0, 1], "quat_wxyz": [1, 0, 0, 0]}}
    given = [{"effectors": [{"tip": "tip"}]}, {"effectors": [{"tip": "tip"}], "cameras": {"top": camera}}]
    before = [seq.robot_description(path, **kw) for kw in given]
    (tmp_path / "base.stl").write_bytes(binary_stl(box(0.1, 0.1, 0.1)))
    after = [seq.robot_description(path, **kw) for kw in given]
    keys = ["version", "urdf", "urdf_sha256", "root", "joints", "effectors", "shapes"]
    assert [list(said) for said in after] == [keys, [*keys, "cameras"]]
    assert [{k: v for k, v in said.items() if k != "shapes"} for said in after] == before
    assert json.loads(json.dumps(after)) == after                     # plain data: it goes in an observation as it is


BOX = box(0.12, 0.05, 0.03, at=(-0.02, 0.01, 0))


@pytest.mark.parametrize("name, data", [
    ("link.stl", binary_stl(BOX)),
    ("LINK.STL", binary_stl(BOX)),
    # a binary file may begin as a text one does: its length says which it is
    ("link.stl", binary_stl(BOX, header=b"solid exported by a drawing program")),
    ("link.stl", text_stl(BOX)),
    ("link.stl", text_stl(BOX).upper().replace(b"\n", b"\r\n").replace(b"      VERTEX", b"\tVERTEX")),
    ("link.obj", obj(BOX)),
    ("link.OBJ", obj(BOX).replace(b"\n", b"\r\n")),
    # a vertex's colour, or its weight, after its three numbers
    ("link.obj", obj(BOX).replace(b"000\n", b"000 0.5 0.5 0.5\n")),
], ids=["binary", "upper-case", "binary-solid", "text", "text-windows", "obj", "obj-windows", "obj-colours"])
def test_an_stl_binary_or_text_and_an_obj_read_alike(tmp_path, name, data):
    path = robot(tmp_path, {"link": f"<collision>{MESH.format(name)}</collision>"}, {name: data})
    assert shapes(path) == {"link": [half_mm(BOX)]}


GOOD = binary_stl(BOX)


@pytest.mark.parametrize("name, data", [
    ("bad.dae", b"<COLLADA/>"), ("bad.ply", b"ply\nformat ascii 1.0\nend_header\n"), ("bad.glb", b"glTF"),
    ("bad.txt", obj(BOX)),
    ("bad.stl", b""), ("bad.stl", binary_stl([])), ("bad.stl", GOOD[:-10]), ("bad.stl", GOOD + b"\0"),
    ("bad.stl", b"solid empty\nendsolid empty\n"),
    ("bad.stl", text_stl(BOX).replace(b"vertex -2.0", b"vertex x-2.0", 1)),
    ("bad.stl", binary_stl(box(float("nan"), 0.1, 0.1))), ("bad.stl", binary_stl(box(float("inf"), 0.1, 0.1))),
    ("bad.stl", binary_stl(box(3e38, 3e38, 3e38))),
    ("bad.obj", b"f 1 2 3\n"), ("bad.obj", obj(BOX) + b"v 0.1 0.2\n"), ("bad.obj", obj(BOX) + b"v 0.1 nan 0.2\n"),
    ("bad.obj", obj(BOX) + b"v 1e200 0 0\n"),
    ("bad.obj", b"version https://git-lfs.github.com/spec/v1\noid sha256:4d7a\nsize 12345\n"),
    # a drawing in millimetres, its `scale` forgotten: 120 m
    ("bad.stl", binary_stl(1000 * BOX)),
], ids=["dae", "ply", "glb", "another", "empty", "no-triangle", "cut-short", "too-long", "no-vertex", "not-a-number",
        "nan", "inf", "far-away", "obj-no-vertex", "obj-two-numbers", "obj-nan", "past-any-size", "not-fetched",
        "millimetres"])
def test_a_mesh_that_does_not_read_leaves_its_whole_link_out_and_raises_nothing(tmp_path, name, data):
    """The robot starts as it did. A link of two meshes, one of which does not read, is left out whole: half of it would
    be taken for all of it."""
    path = robot(tmp_path, {"good": f"<collision>{MESH.format('good.stl')}</collision>",
                            "bad": "".join(f"<collision>{MESH.format(n)}</collision>" for n in ("good.stl", name))},
                 {"good.stl": GOOD, name: data})
    assert shapes(path) == {"good": [half_mm(BOX)]}


def test_a_collision_mesh_that_does_not_read_is_not_stood_in_for_by_what_is_seen(tmp_path):
    path = robot(tmp_path, {"link": f"<visual>{MESH.format('seen.stl')}</visual><collision>{MESH.format('gone.stl')}"
                                    "</collision>"}, {"seen.stl": GOOD})
    assert shapes(path) == {}


def test_a_vertex_five_metres_from_its_link_is_no_part_of_an_arm(tmp_path):
    """Counted in the link's frame: a far one its <origin> brings back is where the URDF puts it."""
    far = '<collision><origin xyz="{} 0 0"/>' + MESH.format("{}") + "</collision>"
    path = robot(tmp_path, {"under": far.format(0, "4.99.stl"), "over": far.format(0, "5.stl"),
                            "moved": far.format(4.9, "near.stl"), "back": far.format(-7, "7.stl")},
                 {"4.99.stl": binary_stl(box(4.99, 0.01, 0.01)),
                  "5.stl": binary_stl([[(5, 0, 0), (0, 0, 0), (0, 0.1, 0)]]),
                  "near.stl": binary_stl(box(0.2, 0.2, 0.2)), "7.stl": binary_stl(box(0.1, 0.1, 0.1, at=(7, 0, 0)))})
    assert list(shapes(path)) == ["under", "back"]


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="a file kept from reading")
def test_a_mesh_this_program_may_not_read_leaves_its_link_out(tmp_path):
    path = robot(tmp_path, {"link": f"<collision>{MESH.format('link.stl')}</collision>"}, {"link.stl": GOOD})
    (tmp_path / "link.stl").chmod(0)
    assert shapes(path) == {}


@pytest.mark.parametrize("named, there", [
    ("meshes/a.stl", "ws/src/my_robot/urdf/meshes/a.stl"),
    ("../meshes/a.stl", "ws/src/my_robot/meshes/a.stl"),
    ("file://{}/anywhere/a.stl", "anywhere/a.stl"),
    # its package's folder: the URDF's own, one beside it, and one kept beside the URDF
    ("package://my_robot/meshes/a.stl", "ws/src/my_robot/meshes/a.stl"),
    ("package://their_arm/meshes/a.stl", "ws/src/their_arm/meshes/a.stl"),
    ("package://their_arm/meshes/a.stl", "ws/src/my_robot/urdf/their_arm/meshes/a.stl"),
    # the package's files copied beside the URDF, or into a folder above it, with no folder of its name
    ("package://their_arm/meshes/a.stl", "ws/src/my_robot/urdf/meshes/a.stl"),
    ("package://their_arm/meshes/a.stl", "ws/src/my_robot/meshes/a.stl"),
    # five folders up is as far as it is looked for
    ("package://their_arm/meshes/a.stl", "meshes/a.stl"),
    ("package://their_arm/meshes/a.stl", "their_arm/meshes/a.stl"),
])
def test_a_mesh_is_found_from_the_folder_of_its_urdf(tmp_path, named, there):
    top = tmp_path / "one"
    folder = top / "ws" / "src" / "my_robot" / "urdf" if "{}" not in named else tmp_path / "urdf"
    folder.mkdir(parents=True)
    file = top / there
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(GOOD)
    path = robot(folder, {"link": f"<collision>{MESH.format(named.format(top))}</collision>"}, {})
    assert shapes(path) == {"link": [half_mm(BOX)]}


def test_a_package_is_looked_for_five_folders_up_the_nearest_first_and_by_its_name_first(tmp_path, monkeypatch):
    folder = tmp_path / "f6" / "f5" / "f4" / "f3" / "f2" / "f1" / "urdf"
    path = robot(folder, {"link": f"<collision>{MESH.format('package://arm/a.stl')}</collision>"}, {})
    # from the working folder's name too, as a script beside the robot is run
    monkeypatch.chdir(folder)
    sizes = {}
    for n, where in enumerate(("..", "../..", "../../../../..", "../../../../../..")):
        for m, inside in enumerate(("arm/a.stl", "a.stl")):
            sizes[f"{where}/{inside}"] = binary_stl(box(0.1 * (n + 1), 0.1 * (m + 1), 0.1))
    beyond = [name for name in sizes if name.startswith("../../../../../..")]
    for name in reversed(sizes):
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_bytes(sizes[name])
        said = shapes(pathlib.Path("robot.urdf"))
        assert said == shapes(path)
        n, m = divmod(list(sizes).index(name), 2)
        assert said == ({} if name in beyond else {"link": [half_mm(box(0.1 * (n + 1), 0.1 * (m + 1), 0.1))]}), name


def ball(count: int, radius: float = 0.1) -> "np.ndarray":
    """Triangles of `count` points spread at random over a ball."""
    points = np.random.default_rng(0).normal(size=(3 * count, 3))
    return (radius * points / np.linalg.norm(points, axis=1, keepdims=True)).reshape(-1, 3, 3)


def test_a_round_mesh_is_at_most_96_of_its_own_vertices_the_outermost_every_way(tmp_path):
    mesh = ball(4000)
    path = robot(tmp_path, {"link": f"<collision>{MESH.format('ball.stl')}</collision>"},
                 {"ball.stl": binary_stl(mesh)})
    [piece] = shapes(path)["link"]
    assert 90 <= len(piece) <= 96 and set(piece) <= set(half_mm(mesh))
    # whichever way one looks at it, the hull round them is within 4 mm of the ball, 100 mm in radius
    ways = np.random.default_rng(1).normal(size=(500, 3))
    ways /= np.linalg.norm(ways, axis=1, keepdims=True)
    reach = (np.array(piece) * 0.0005 @ ways.T).max(axis=0)
    assert (0.1 - reach).max() < 0.004, (0.1 - reach).max()


# numpy's threads turn idle for a while as it is imported: measured once they rest
TIMED = """
import sys, time
import numpy, seq
time.sleep(0.5)
cpu, own = time.process_time(), time.thread_time()
assert "shapes" in seq.robot_description(sys.argv[1])
print(time.process_time() - cpu, time.thread_time() - own)
"""


def test_a_large_mesh_is_read_on_the_programs_own_thread_alone(tmp_path):
    """300,000 vertices, on the thread that asks. numpy's own `@` hands each product to a thread a core, which wait for
    each other: on a busy computer, with the numpy that ROS 2 Humble has, reading one arm so took a minute."""
    path = robot(tmp_path, {"link": f"<collision>{MESH.format('ball.stl')}</collision>"},
                 {"ball.stl": binary_stl(ball(100_000))})
    ran = subprocess.run([sys.executable, "-c", TIMED, str(path)], cwd=ROOT,
                         env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
    every, own = map(float, ran.stdout.split())
    assert every < 1.5 * own + 0.02, f"{every:.3f} s of every thread, {own:.3f} s of its own"


def test_a_robot_of_more_than_6000_points_is_said_with_fewer_and_then_not_at_all(tmp_path):
    links = {f"link_{i}": f"<collision>{MESH.format('ball.stl')}</collision>" for i in range(130)}
    data = {"ball.stl": binary_stl(ball(4000))}
    counts = {}
    for n in (60, 70, 130):
        said = shapes(robot(tmp_path / str(n), dict(list(links.items())[:n]), data))
        counts[n] = [len(piece) for pieces in said.values() for piece in pieces]
    assert len(counts[60]) == 60 and all(90 <= c <= 96 for c in counts[60])
    assert len(counts[70]) == 70 and all(44 <= c <= 48 for c in counts[70])
    assert counts[130] == []


def test_a_robot_of_more_than_128_meshes_has_no_shapes(tmp_path):
    """Its policy holds each piece against every other: of a robot cut into hundreds of them that takes minutes."""
    links = {f"link_{i}": f"<collision>{MESH.format('box.stl')}</collision>" for i in range(129)}
    data = {"box.stl": binary_stl(box(0.1, 0.1, 0.1))}
    assert len(shapes(robot(tmp_path / "128", dict(list(links.items())[:128]), data))) == 128
    assert shapes(robot(tmp_path / "129", links, data)) == {}


ARM_PY = """import pathlib

import sequence_ai


@sequence_ai.arm(name="{name}", hardware="robot.urdf")
class Arm_user:
    def __init__(self):
        self.description = sequence_ai.robot_description(pathlib.Path(__file__).with_name("robot.urdf"))

    def observation(self, raw):
        return {{**raw, "robot_description": self.description}}

    def action(self, native, state):
        return native
"""


@pytest.mark.parametrize("official", [True, False])
def test_one_of_the_platforms_own_arms_says_none_and_reads_no_mesh(tmp_path, monkeypatch, official):
    """Its agents have its shape, and its meshes take a small computer seconds to read. An arm of one's own says it, and
    so does what is described once an official arm is made."""
    from sequence_ai.arms import robot as arms
    from sequence_ai.arms import shapes as reader

    read, vertices = [], reader._vertices
    monkeypatch.setattr(reader, "_vertices", lambda path: (read.append(path), vertices(path))[1])
    name = f"shaped-{'official' if official else 'own'}"
    path = robot(tmp_path / name, {"link": f"<collision>{MESH.format('link.stl')}</collision>"},
                 {"link.stl": GOOD})
    (path.parent / "arm.py").write_text(ARM_PY.format(name=name))
    made = arms._made(name, name.ljust(64, "0"), path.parent, official=official)
    said = made.observation({})["robot_description"]
    assert ("shapes" in said, len(read)) == ((False, 0) if official else (True, 1))
    assert "shapes" in seq.robot_description(path)


def test_a_mesh_too_large_to_hold_is_not_read(tmp_path, monkeypatch):
    from sequence_ai.arms import shapes as reader

    path = robot(tmp_path, {"link": f"<collision>{MESH.format('link.stl')}</collision>"}, {"link.stl": GOOD})
    monkeypatch.setattr(reader, "MOST_BYTES", len(GOOD) - 1)
    assert shapes(path) == {}
    (tmp_path / "link.stl").write_bytes(binary_stl(BOX[:-2]))
    assert list(shapes(path)) == ["link"]


def test_a_description_made_at_every_frame_reads_its_meshes_once_and_a_changed_one_anew(tmp_path):
    """A robot whose observation() calls robot_description() each time keeps its pace: a mesh is read again only where
    its file is another's by its time or its size."""
    path = robot(tmp_path, {"link": f"<collision>{MESH.format('link.stl')}</collision>"}, {"link.stl": GOOD})
    first = seq.robot_description(path)["shapes"]
    mesh = tmp_path / "link.stl"
    was = mesh.stat()
    mesh.write_bytes(binary_stl(BOX + 0.1))
    os.utime(mesh, ns=(was.st_atime_ns, was.st_mtime_ns))
    assert seq.robot_description(path)["shapes"] == first             # nothing says it is another: not read
    os.utime(mesh, ns=(was.st_atime_ns, was.st_mtime_ns + 1_000_000_000))
    assert seq.robot_description(path)["shapes"] != first and shapes(path) == {"link": [half_mm(BOX + 0.1)]}


def test_import_sequence_ai_reads_neither_numpy_nor_the_shapes():
    ran = subprocess.run([sys.executable, "-c", "import sys, sequence_ai, seq\nseq.robot_description\n"
                          "print([m for m in ('numpy', 'sequence_ai.arms.shapes') if m in sys.modules])"],
                         cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    assert ran.stdout.strip() == "[]", ran.stdout + ran.stderr
