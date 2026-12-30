"""
The open `seq` command tree: `sequence init`, `sequence serve` and `sequence weights get`, their arguments and their help -
`build_parser()`, which seq/cli.py's `main` parses argv with (seq/cli.py keeps the dispatch). sequence-cloud, GS's
client for its platform, mounts the platform's commands - deploy, policy, gpu, account and the rest - on the same tree
through the `seq.commands` entry point (sequence_ai/_core/plugins.py), its overview with them; without it, typing
one of their names says where it is.
Building the parser stays cheap: a command's heavy imports live inside the command, so `sequence --help` loads neither numpy
nor mujoco.
"""
from __future__ import annotations

import argparse
import textwrap
from typing import Any

from sequence_ai._core.plugins import loaded, needs_cloud
from sequence_ai.engine.compiled import tensorrt_install as _tensorrt_install


class _DescFromHelp(argparse._SubParsersAction):
    """A subcommand's own --help should say what it does, not list its arguments alone. A command added with a one-line
    `help=` (what the parent's command list shows) and no `description=` gets that help as its description too, so `seq
    <cmd> --help` opens with it; a command that gives a fuller `description=` of its own keeps it. The help stays as the
    parent's list wants it (lower-case, to read after the command name); its description leads a page of its own, so its
    first letter is upper-cased - a description reads as a sentence, and the hand-written ones already begin capital.
    
"""

    def add_parser(self, name, **kwargs):
        help_text = kwargs.get("help")
        if help_text and not kwargs.get("description"):
            kwargs["description"] = help_text[0].upper() + help_text[1:]
        return super().add_parser(name, **kwargs)





_ELSEWHERE: dict = {}



_SAME = (("rm", "remove", "delete"), ("ls", "list"))


def _same(value: str, choices: Any) -> str | None:
    """The command among `choices` that `value` names another way (_SAME): the first word of its group that this level
    has; None when `value` is in no group, or the level has none of its group's words."""
    for words in _SAME:
        if value in words:

            return next((word for word in words if word in choices), None)
    return None


_CLOUD_COMMANDS = frozenset("deploy policy volume secret audit models gpus gpu account storage usage training".split())

_CLOUD_TRAIN = ("--gpu", "--max-usd", "--method", "--steps", "--budget", "--online")







_KEY_NOW = ("set SEQUENCES_API_KEY to a key made in the console (https://app.generalsequences.com/keys/): every call is "
            "sent with it")
_REPLACED = {
    **dict.fromkeys(("login", "logout", "profile", "key", "account set", "account delete"), _KEY_NOW),

    "billing": "sequence account says your balance, this month's spend and the card saved on your account, sequence "
               "usage what each machine cost",
}


def _replaced(typed: str) -> str | None:
    """The line `sequence <typed>` is refused with where sequence-ai 0.70.0 removed it (_REPLACED), else None."""
    now = _REPLACED.get(typed)
    return f"error[invalid_request]: `{PROG} {typed}` is no command since sequence-ai 0.70.0: {now}\n" if now else None


def _meant(prog: str, value: str, choices: list[str]) -> list[str]:
    """The one or two commands `prog value` most likely meant: a command elsewhere the word names, else the nearest
    spellings among `choices`; none when nothing is near. (A word that names one of `choices` another way runs it, and
    never reaches here: _SAME.)"""
    import difflib

    if value in _ELSEWHERE:
        return list(_ELSEWHERE[value])
    return [f"{prog} {c}" for c in difflib.get_close_matches(value, choices, n=2, cutoff=0.6)]



def _camera(text: str) -> tuple[str, str]:
    """--camera top=up: a camera by the name the policy or its arm reads, and the one the dataset has for it."""
    name, eq, own = text.partition("=")
    if not (name and own):
        raise argparse.ArgumentTypeError(f"{text!r}: NAME=ITS, the name it is read by and the dataset's own (top=up)")
    return name, own


def convert_args(p: argparse.ArgumentParser) -> None:
    """What a command that makes a dataset of recordings is told of them, where they do not say it themselves."""
    names = [lambda text: [name for name in text.split(",") if name], "NAME[,NAME]"]
    p.add_argument("--task", default=None, metavar="WORDS",
                   help="what the robot was asked to do, for recordings that do not say: \"open the cabinet\"")
    p.add_argument("--fps", type=float, default=None,
                   help="how many frames a second were kept, for recordings that do not say (ALOHA's own recorder: 50)")
    p.add_argument("--action", type=names[0], default=None, metavar=names[1],
                   help="the arrays the action is, joined in this order, for files that name them another way")
    p.add_argument("--state", type=names[0], default=None, metavar=names[1], help="and those the robot's state is")
    p.add_argument("--camera", action=_Cameras, type=_camera, default=None, metavar="NAME=ITS",
                   help="a camera by the name it is to have, and its array: top=cam_high (repeat it for each; the others "
                        "are left out)")
    p.add_argument("--bgr", action="store_true", help="red and blue of its pictures are the other way round")


class _Cameras(argparse.Action):
    """--camera, once for each name: of one said twice, one of the two would be passed by."""

    def __call__(self, parser, namespace, value, option_string=None) -> None:
        held = getattr(namespace, self.dest) or []
        name, own = value
        if (was := dict(held).get(name, own)) != own:
            raise argparse.ArgumentError(self, f"{name} is given twice, as {was} and as {own}")
        setattr(namespace, self.dest, [*held, value])


def _tolerance(text: str):
    """--tolerance: a number, or max_abs=...,mean_abs=...,cosine=... (sequence_ai.engine.optimize's tolerance)."""
    try:
        return float(text)
    except ValueError:
        pass
    out = {}
    for part in text.split(","):
        name, eq, value = part.partition("=")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r}: a number, or max_abs=...,mean_abs=...,cosine=...") from None
        if not eq:
            raise argparse.ArgumentTypeError(f"{text!r}: a number, or max_abs=...,mean_abs=...,cosine=...")
    return out



PROG = "sequence"


class _Help(argparse.HelpFormatter):
    """argparse's help with each word whole on its line: a task's, an arm's or a range's name (stack-blocks=20,*=5,
    franka-fr3:2, 10-19) is never broken at its hyphen, nor a word longer than the line cut, so what a reader copies
    off `sequence <command> --help` is the name as it is typed."""

    def _split_lines(self, text: str, width: int) -> list:
        return textwrap.wrap(self._whitespace_matcher.sub(" ", text).strip(), width, break_on_hyphens=False,
                             break_long_words=False)

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        return textwrap.fill(self._whitespace_matcher.sub(" ", text).strip(), width, initial_indent=indent,
                             subsequent_indent=indent, break_on_hyphens=False, break_long_words=False)


class _RawHelp(argparse.RawDescriptionHelpFormatter, _Help):
    """`sequence --help`'s: its overview as it is written, its options' words whole (_Help)."""


class _Parser(argparse.ArgumentParser):
    """seq's parser, its subcommands' too (argparse makes those of the parent's class): a command it does not have is
    said in one line with the one or two it most likely meant (_meant), where argparse printed its usage and every
    command at that level - a usage error still, ended as argparse ends one, exit 2.
"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:

        kwargs.setdefault("formatter_class", _Help)
        super().__init__(*args, **kwargs)

    def parse_args(self, args: Any = None, namespace: Any = None) -> argparse.Namespace:
        """argparse's own, but for a word left over after a command sequence-ai 0.70.0 cut its subcommands from:
        `sequence account set` is said as removed, with what does its work now (_REPLACED), where argparse printed its
        usage and "unrecognized arguments: set". Every other leftover word is argparse's error, word for word."""
        parsed, extra = self.parse_known_args(args, namespace)
        if extra:
            removed = _replaced(f"{getattr(parsed, 'cmd', None)} {extra[0]}")
            if removed:
                self.exit(2, removed)
            flag = extra[0].partition("=")[0]
            if getattr(parsed, "cmd", None) == "train" and flag in _CLOUD_TRAIN and not loaded("seq.commands"):
                self.exit(2, f"error[invalid_request]: {needs_cloud(f'`{PROG} train {flag}`')}\n")

            from gettext import gettext as _

            self.error(_("unrecognized arguments: %s") % " ".join(extra))
        return parsed

    def _get_values(self, action: argparse.Action, arg_strings: list) -> Any:
        """argparse's own, but a command named another way (_SAME) is the command: `sequence policy delete NAME` reads as
        `sequence policy rm NAME`, so its parser, its --yes and its question are rm's, and the command it runs reads rm
        (args.policy_cmd). argparse hands a subcommand's word here first, before checking it (_check_value) and before
        its action picks the subcommand's parser, in every Python sequence-ai takes (3.10-3.15)."""
        if isinstance(action, argparse._SubParsersAction) and arg_strings and arg_strings[0] not in action.choices:
            same = _same(arg_strings[0], action.choices)
            if same is not None:
                arg_strings = [same, *arg_strings[1:]]
        return super()._get_values(action, arg_strings)

    def _check_value(self, action: argparse.Action, value: Any) -> None:
        if isinstance(action, argparse._SubParsersAction) and value not in action.choices:
            typed = f"{self.prog[len(PROG):]} {value}".strip()
            removed = _replaced(typed)
            if removed:

                self.exit(2, removed)
            if self.prog == PROG and value in _CLOUD_COMMANDS and not loaded("seq.commands"):


                self.exit(2, f"error[invalid_request]: {needs_cloud(f'`{PROG} {value}`')}\n")
            meant = _meant(self.prog, value, list(action.choices))
            said = (f"did you mean {' or '.join(f'`{m}`' for m in meant)}?" if meant
                    else f"`{self.prog} --help` lists them")

            self.exit(2, f"error[invalid_request]: `{self.prog} {value}` is no command: {said}\n")
        super()._check_value(action, value)


def _port(text: str) -> int:
    """`--port`: past what a port can be, the socket raises an OverflowError of its own."""
    if not text.isdigit() or int(text) > 65535:
        raise argparse.ArgumentTypeError(f"{text}: a port is a whole number from 1 to 65535")
    return int(text)


def _version() -> str:


    from sequence_ai import __version__

    return __version__





_OVERVIEW = """\
Serve a robot policy from this machine and connect a robot to it - no account, no key, a CPU is enough: sequence
serve toy-policy, then sequence_ai.connect("http://127.0.0.1:8000", token="...") with the token it prints, which
waits until it can answer, observe() and act().

  serve [folder]            serve a @sequence_ai.policy from this machine, on a CPU or a GPU: toy-policy needs no
                            key; hf:// weights are downloaded from Hugging Face, a template's with your key; a
                            robot connects with connect("http://127.0.0.1:8000", token="...") and the token it
                            prints - from another machine, with this machine's address on your network in place
                            of 127.0.0.1
  run <policy>              on the computer your arm's cameras are plugged into: a policy trained from your recordings
                            drives the arm they were made with. Nothing moves until you press Enter
  check <url|name>          what is on, and what is not, between this machine and a policy server, or a deployment
                            on GS's platform by its name
  init <template> [dir]     start from a policy template (sequence init --list)
  weights get <template>    download a template's weights, each where sequence serve reads it
  train [folder]            train a @sequence_ai.policy on a dataset, by the loss and the optimizer its class has
  doctor                    what this machine has for sequence-ai, and what it lacks
  skill                     teach your coding assistant (Claude Code, Codex, Cursor ...) to deploy a policy
  data show <dataset>       what a LeRobot dataset holds, and which of its episodes cannot be trained on
  data label <dataset> ...  label its episodes, by their numbers, a success or a failure
  data export <recording>   a robot's recordings as a LeRobot v3.0 dataset, or JSON lines
  data convert <folder>     recordings in HDF5 (ALOHA, robomimic, LIBERO, Isaac Lab) as a LeRobot v3.0 dataset
  arm check [folder]        whether a folder is an arm to push (@arm in arm.py, its URDF), or what keeps it from it

Behind a proxy, every command and a robot's connection read HTTPS_PROXY, HTTP_PROXY, ALL_PROXY and NO_PROXY:
`sequence doctor` says which way GS's platform is reached. `sequence <command> --help` tells more.
"""


def _group(ap: argparse.ArgumentParser, sub: Any, name: str, description: str) -> Any:
    """A category: `seq <name> <command>`. Kept on the parser so a bare `seq <name>` can print its commands."""
    p = sub.add_parser(name, description=description)
    ap.seq_groups[name] = p
    return p.add_subparsers(dest=f"{name}_cmd", metavar="<command>", action=_DescFromHelp)



def _overview() -> str:
    """`sequence --help`'s overview."""
    return _OVERVIEW



def build_parser() -> argparse.ArgumentParser:
    """The `seq` command tree: init, serve and weights get, and every command sequence-cloud mounts (its register(ap,
    sub), the `seq.commands` entry point). Exposed (not inlined into `main`) so tests can drive it."""
    ap = _Parser(prog=PROG, description=_overview(), formatter_class=_RawHelp)
    ap.seq_groups = {}
    ap.add_argument("--version", action="version", version=f"{PROG} {_version()}")

    ap.add_argument("--base-url", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--json", action="store_true", help="print what the command read as JSON, for scripts")
    sub = ap.add_subparsers(dest="cmd", metavar="<command>", help="one of the commands above", action=_DescFromHelp)

    p = sub.add_parser("init", description="Start from a policy template, or an arm, from the platform.")
    p.add_argument("template", nargs="?",
                   help="a template `sequence init --list` names (pi05-droid)")
    p.add_argument("dest", nargs="?", default=None,
                   help="the directory to create (default: the template's name): a policy deploys under it")
    p.add_argument("--list", action="store_true", dest="list_only", help="list the templates, by kind")
    p.add_argument("--no-source", action="store_true", dest="no_source",
                   help="do not download a template's large upstream sources (third_party/SOURCES.json) - the image "
                        "installs them from their official packages either way")




    p = sub.add_parser("serve", description="Serve a folder's @sequence_ai.policy, or an official template's by its "
                                            "name, from this machine until Ctrl-C: the class "
                                            "built as the platform builds it - its init= filled, hf:// weights "
                                            "downloaded from Hugging Face, a template's with your key into "
                                            "~/.cache/sequence-ai/weights and checked by "
                                            "their sha256 - a @sequence_ai.concurrent policy's acts batched in its "
                                            "sizes as the platform batches them. A robot on this machine connects with "
                                            "sequence_ai.connect(\"http://127.0.0.1:8000\", token=\"...\") and the "
                                            "token it prints, one on another machine with this machine's address on "
                                            "your network in place of 127.0.0.1: the line it prints as it starts says "
                                            "both. What the folder's code imports must be "
                                            "installed here, as its image installs it (requirements-policy.lock).")


    p.add_argument("folder", nargs="?", default=".",
                   help="the folder `sequence init` made, one .py file holding the policy, or an official template's "
                        "name (pi05-droid), whose code is kept in ~/.cache/sequence-ai/templates as "
                        "`sequence init` writes it; a folder here of that name is served instead (default: this "
                        "folder)")
    p.add_argument("--name", default=None, help="the policy to serve, when the folder holds several")
    p.add_argument("--time", action="store_true",
                   help="time the policy on this machine and serve nothing: built and warmed up as served, the "
                        "speed-ups kept, then each batch size's first call and the p50, p95 and p99 of "
                        "100 more on its @sequence_ai.sample, and the GPU memory it held")
    p.add_argument("--port", type=_port, default=8000, help="the port it listens on (default 8000)")
    p.add_argument("--host", default=None,
                   help="the address it listens on (default: every address of this machine; 127.0.0.1: this one only)")
    p.add_argument("--weights", action="append", default=None, metavar="[PART=]DIR",
                   help="a folder holding the weights, read instead of downloading them; PART=DIR for a named part "
                        "(repeat it for each). A folder sequence train wrote goes over the policy's own weights: "
                        "name both where those are a folder of yours")
    p.add_argument("--token", default=None,
                   help="the token each robot must send, sequence_ai.connect(url, token=...): none given, "
                        "$SEQ_SERVE_TOKEN, or one made and printed as it starts ('': no token)")
    p.add_argument("--tls", action="store_true",
                   help="serve HTTPS, on a certificate made for this user the first time and kept in "
                        "~/.config/sequence-ai/tls: a robot connects to https://127.0.0.1:<port> (this machine's "
                        "address on your network from another) with the "
                        "SHA-256 fingerprint it prints, sequence_ai.connect(url, token=..., fingerprint=...), and "
                        "accepts no other certificate")
    p.add_argument("--no-cuda-graphs", action="store_const", const=False, dest="cuda_graphs", default=None,
                   help="do not replay the policy's modules from CUDA graphs (tried by default on a PyTorch policy, "
                        "kept where the answers stay the same, bit for bit, on its sample episode, and acts are at "
                        "least 10%% faster)")
    p.add_argument("--cuda-graphs", action="store_const", const=True, dest="cuda_graphs",
                   help="try them on a JAX policy too, as XLA's command buffers (not tried on one by default)")
    p.add_argument("--no-whole-graph", action="store_const", const=False, dest="whole_graph", default=None,
                   help="do not replay an act's whole call into the model as one CUDA graph (tried by default on a "
                        "PyTorch policy, kept where the answers stay the same, bit for bit, and acts are at least "
                        "10%% faster)")
    p.add_argument("--whole-graph", action="store_const", const=True, dest="whole_graph",
                   help="try it on a JAX policy too, its loops in XLA's command buffers (not tried on one by default)")
    p.add_argument("--torch-compile", action="store_true", dest="torch_compile",
                   help="try torch.compile on the modules acts spend their time in (changes the answers: needs "
                        "--tolerance)")
    p.add_argument("--fused-kernels", action="store_true", dest="fused_kernels",
                   help="try fused kernels for their norms, gated activations and rotary embeddings (needs --tolerance)")
    p.add_argument("--tensorrt", action="store_true",
                   help="try TensorRT on those modules, TF32 off; needs --tolerance, and TensorRT: "
                        + _tensorrt_install())
    p.add_argument("--precision", choices=["fp32", "fp16", "fp8"], default=None,
                   help="try those modules in float16 or float32, or their linear layers in fp8 on a GPU of compute "
                        "capability 8.9 or later (needs --tolerance; by default the model keeps its own dtype)")
    p.add_argument("--cfg-parallel", action="store_true", dest="cfg_parallel",
                   help="on a server of two processes (torchrun --nproc-per-node 2), try running the half of each "
                        "guidance batch on each (needs --tolerance)")
    p.add_argument("--pipeline-parallel", action="store_true", dest="pipeline_parallel",
                   help="on a server of two processes or more (torchrun --nproc-per-node N), try splitting the "
                        "model's blocks into one stage each, its calls passed through them in parts (needs "
                        "--tolerance)")
    p.add_argument("--tolerance", type=_tolerance, default=None, metavar="LIMIT",
                   help="the difference from eager mode's answers you accept for the switches above: a number (the "
                        "largest absolute difference), or max_abs=...,mean_abs=...,cosine=...")

    p = sub.add_parser("run", description="Drive an SO-100, an SO-101 or a Universal Robots arm with a policy trained "
                                          "from its recordings: run it on the computer the cameras are plugged into, "
                                          "for an SO-100 or SO-101 in the terminal you recorded in. It finds the arm "
                                          "and the cameras by themselves, and asks where it is not sure. Nothing moves "
                                          "until you press Enter, and any key stops the arm where it is.")
    p.add_argument("name", metavar="policy", help="the policy, by its name on your Inference page")
    p.add_argument("--task", metavar='"..."', help="what the arm should do, in words like the ones you recorded with "
                                                   "(default: the recordings' own)")
    p.add_argument("--no-record", dest="record", action="store_false",
                   help="keep nothing of what its cameras see. By default a try that you stop and give Y or N, or that you "
                        "show it by hand, is kept on this computer alone, in ~/<policy>-tries, to train on with your recordings")

    p = sub.add_parser("record", description="The first recordings of a job, for a Universal Robots arm with a Robotiq "
                                             "gripper: run it on the computer the cameras are plugged into. You lead the "
                                             "arm through the job by hand 5 times, and it does the job alone from there on "
                                             "and records it. It is let go of, and moves, only once you press Enter.")
    p.add_argument("name", metavar="policy", help="what to call the policy that will learn from them")
    p.add_argument("--many", type=int, default=100, help="how many it records by itself (default: 100)")

    p = sub.add_parser("train", description="Train a folder's @sequence_ai.policy on this machine, by the loss and the "
                                            "optimizer its class has: @sequence_ai.loss(steps=, batch_size=) on the "
                                            "method that returns a batch's loss, @sequence_ai.optimizer on the one "
                                            "that returns the optimizer, and @sequence_ai.lora(rank=) for a LoRA. The "
                                            "class is built as "
                                            "sequence serve builds it. A run that was stopped - Ctrl-C, a machine "
                                            "taken away - goes on where it was when the command is run again. What "
                                            "training changed is written to one folder, which sequence serve --weights "
                                            "takes. Needs pip install 'sequence-ai[train]' torch.")
    p.add_argument("folder", nargs="?", default=".",
                   help="the folder `sequence init` made, one .py file holding the policy, or an official template's "
                        "name (default: this folder)")
    p.add_argument("--dataset", action="append", required=True, metavar="DATASET",
                   help="a LeRobot dataset to train on: its folder, or hf://org/name (repeat it to train on several "
                        "together)")
    p.add_argument("--arm", default=None, metavar="ARM",
                   help="for a dataset of the robot's own units, the arm that turns each frame into the policy's: the "
                        "one the robot recorded it with (connect(arm=, record=)), or, for a teleoperated recording or "
                        "a public dataset, one that has recorded(row). Its folder, written as a path (./arm), or its "
                        "name")
    p.add_argument("--camera", action=_Cameras, type=_camera, default=None, metavar="NAME=ITS",
                   help="read a camera the dataset has under another name: the name the arm or the policy reads, and "
                        "the dataset's own, both without observation.images. (--camera top=up; repeat it for each)")
    p.add_argument("--task", default=None, metavar="WORDS",
                   help="what the robot is asked to do in every episode, in place of what the dataset says: --task "
                        "\"fold the towel\", the words you will send it as it runs (default: the dataset's own)")
    p.add_argument("--name", default=None, help="the policy to train, when the folder holds several")
    p.add_argument("--weights", action="append", default=None, metavar="[PART=]DIR",
                   help="a folder holding the weights to start from, read instead of downloading them; PART=DIR for a "
                        "named part (repeat it for each). A folder an earlier sequence train wrote is where this one "
                        "begins, normalizing by that one's data")
    p.add_argument("--hold-out", type=int, default=None, metavar="N",
                   help="keep N episodes out of the training, evenly spaced, and say how far the policy's answers are "
                        "from what was done in them, before the training and after it: a few minutes more. It says "
                        "whether the training went wrong, not how often the robot will finish the task (default: train "
                        "on every episode, and test nothing)")
    p.add_argument("-o", "--out", default=None, help="the folder to write (default: ./<the policy's name>-trained)")

    wsub = _group(ap, sub, "weights", "An official template's weights on this machine, each file checked by its sha256: "
                                      "what `sequence serve` reads.")
    p = wsub.add_parser("get", help="download a template's weights",
                        description="Download each of an official template's weights, where `sequence serve` of it "
                                    "reads them: with your key into ~/.cache/sequence-ai/weights, each file checked by "
                                    "its sha256, and those on Hugging Face from there. Files already there are kept, "
                                    "so a run again downloads what is missing alone. Prints the folder alone, of several "
                                    "weights the first's, and on stderr what it downloads and, of several, each as "
                                    "NAME=FOLDER, as sequence serve --weights takes it.")
    p.add_argument("template", help="a template `sequence init --list` names (pi05-droid)")
    p.add_argument("--dir", default=None, help="the folder to download into; of several weights, each beside the "
                                               "template's own into a folder of its name there")

    dsub = _group(ap, sub, "data", "The datasets that sequence train learns from, on this machine: looked through, "
                                   "labelled, and made of a robot's recordings.")
    p = dsub.add_parser("show", help="what a dataset holds, and which of its episodes cannot be trained on",
                        description="Look through a LeRobot dataset, v3.0 or v2.1: how many episodes and frames it "
                                    "holds, its cameras, its numbers, its tasks and how many episodes are labelled a "
                                    "success. Then, by its number and with the file, each episode that cannot be "
                                    "trained on - a video cut short, a frame missing, a NaN among its actions - which "
                                    "sequence train leaves out, and each worth a look, which it does not. Of a robot "
                                    "with two arms it looks at a few pictures too, and says so when the cameras on "
                                    "its wrists look swapped. sequence --json data show prints it as JSON.")
    p.add_argument("folder", metavar="dataset", help="its folder, or hf://org/name, which is downloaded")
    p = dsub.add_parser("label", help="label episodes a success or a failure",
                        description="Label episodes of a LeRobot dataset, by their numbers and ranges of them: "
                                    "sequence data label ./towels 3 7 12-20 --success. sequence train learns from the "
                                    "successes, and from every episode of a dataset that labels none. The label is "
                                    "`success` in the dataset's own list of its episodes (meta/episodes): nothing else "
                                    "in it changes.")
    p.add_argument("folder", metavar="dataset", help="its folder")
    p.add_argument("episodes", nargs="+", metavar="episode", help="their numbers, and ranges of them: 3 7 12-20")
    said = p.add_mutually_exclusive_group(required=True)
    said.add_argument("--success", action="store_true", help="the robot did what it was asked to")
    said.add_argument("--failed", action="store_true", help="it did not")
    p = dsub.add_parser("convert", help="recordings in HDF5 (ALOHA, robomimic, LIBERO, Isaac Lab) as a dataset",
                        description="Make a LeRobot v3.0 dataset of a robot's recordings: a folder of HDF5 files, one an "
                                    "episode as ALOHA's and ACT's recorders write them, or many in a file as robomimic, "
                                    "MimicGen, LIBERO and Isaac Lab do, or those a recorder of your own policy server "
                                    "saved. It says what it takes for the action, the state and the cameras before it "
                                    "begins, and which recordings are left out and why. Numbers and pictures go in as "
                                    "your robot's program had them. Run again after a stop, or after recording more, it "
                                    "converts only what is not there. Needs pip install 'sequence-ai[data]'.")
    p.add_argument("recordings", nargs="+", help="the recordings: files, or folders holding them")
    p.add_argument("-o", "--out", required=True, help="the folder to write the dataset to")
    convert_args(p)
    p = dsub.add_parser("export", help="a robot's recordings as a LeRobot v3.0 dataset, or JSON lines",
                        description="Write the recordings named - files that a recorder of your own policy server "
                                    "saved (python -m sequence_ai.network.record), whatever they are called, or "
                                    "folders of them - as one LeRobot v3.0 dataset: a frame for every step observed, "
                                    "each camera an H.264 video, every other number an array, the action each step was "
                                    "given, each episode's instruction its task and its label its success. --format "
                                    "jsonl writes every item as a line of JSON instead, a file a recording. The "
                                    "LeRobot format needs pyarrow: pip install 'sequence-ai[data]'.")
    p.add_argument("recordings", nargs="+", help="the recordings: the files a recorder saved, or folders holding them")
    p.add_argument("-o", "--out", required=True, help="the folder to write the dataset to")
    p.add_argument("--format", choices=["lerobot", "jsonl"], default="lerobot", help="lerobot (default) or jsonl")
    p.add_argument("--fps", type=float, default=None,
                   help="the dataset's frame rate (default: the pace its robots observed at)")




    from sequence_ai import check as _check

    _check.add_arguments(sub.add_parser("check", description=_check.DESCRIPTION))

    from sequence_ai import doctor as _doctor

    sub.add_parser("doctor", description=_doctor.DESCRIPTION)


    p = sub.add_parser("skill", description="Teach your coding assistant to deploy a robot policy with General "
                                            "Sequences: writes the skill that Claude Code, Codex, Cursor, Gemini CLI "
                                            "and GitHub Copilot read into this folder, at .claude/skills/sequence and "
                                            ".agents/skills/sequence. Then ask it, in your policy's repository: "
                                            "\"Deploy this policy with General Sequences.\" Run it again after "
                                            "installing a newer sequence-ai. It needs no key.")
    p.add_argument("--global", action="store_true", dest="everywhere",
                   help="write it into your home folder instead, for every project on this machine")

    for plugin in loaded("seq.commands"):
        plugin.register(ap, sub)


    if "arm" not in sub.choices:
        arms = _group(ap, sub, "arm", "An arm - one robot - in a folder: its arm.py's @arm class and its URDF")
        p = arms.add_parser("check", help="say whether a folder is an arm to push, or what keeps it from being one",
                            description="Check a folder as `sequence arm push` would: its arm.py imports and names one "
                                        "@arm class with observation(raw) and action(native, state), its URDF "
                                        "(hardware=) reads, is one tree, has finite limits on its revolute and "
                                        "prismatic joints and its meshes are in the folder. Prints the arm and its "
                                        "package's sha256 as JSON, or says, a line each, what keeps it from being "
                                        "pushed. Imports arm.py; nothing is sent anywhere.")
        p.add_argument("folder", nargs="?", default=".", help="the arm's folder, with its arm.py (default: this one)")
        p.set_defaults(open_arm=True)
    return ap
