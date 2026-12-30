"""
`sequence` — the open command line: start from a template (`sequence init`), serve a policy from this machine's GPU
(`sequence serve`) and download a template's weights (`sequence weights get`). sequence-cloud, GS's client for its
platform, adds the platform's commands - deploy, policy, gpu, account and the rest - to this same command through the
`seq.commands` entry point (sequence_ai/_core/plugins.py): this file parses argv, runs its own three commands and hands
every other to it - a shell command's own words (split), whether it prints JSON (json_ok), your clock (prepare), the run
(dispatch) and a failure's report (report); the command tree is seq/cli_parser.py, which it mounts its commands on
(register).

WHY running `sequence` is import-deterministic where `python -c` is not: a console script's `sys.path[0]` is the
launcher directory, so the current directory is never prepended to the path. `python -c` prepends the cwd, so
running it from a checkout that ships a top-level `sequence_ai/base/` shadows the installed one — the exact trap a
monorepo dev hits. `sequence` sidesteps it: the user types `sequence deploy`, never `python -c`.
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from seq._http import RetryReads
from seq.cli_json import _print_json
from seq.cli_parser import build_parser
from seq.errors import SeqAuthoringError
from seq.hub import LeftDownloading
from sequence_ai._core.plugins import first
from sequence_ai._core.printable import printable as _printable
from sequence_ai.errors import InvalidRequest, NotFound, SequencesError


_OWN = ("init", "serve", "run", "record", "train", "weights", "data", "check", "doctor", "skill")


def main(argv: list[str] | None = None) -> int:
    """`seq …`: parse, run the command, and the exit code. While it runs, the library's transport sends through
    RetryReads too, so a read it makes (`sequence models`, `sequence gpus`, `sequence account`, a policy's status) rides out a failing
    connection as the command's own clients' reads do; put back once it ends - a robot's process never runs this.
    A command whose reader stops reading - `| grep -q` that found what it looked for, `| head` that has its lines - ends
    there, quietly, with PIPE_CLOSED: every command alike, the platform's too, as each runs under this, never with a
    BrokenPipeError traceback."""
    from sequence_ai._core import proxy, transport

    _as_printed(sys.stdout)

    out = _Watched(sys.stdout)
    sys.stdout = out
    transport.send_through(RetryReads)


    proxy.say_through(lambda text: print(text, file=sys.stderr))
    try:
        code = _main(argv)
        try:
            out.flush()
        except ValueError:
            pass
        return code
    except BrokenPipeError:
        if not _reader_gone(out):
            raise
        return PIPE_CLOSED
    except SystemExit:


        if _reader_gone(out):
            return PIPE_CLOSED
        raise
    finally:
        transport.send_through(None)
        proxy.say_through(None)
        if sys.stdout is out:
            sys.stdout = out.stream






PIPE_CLOSED = 141


class _Watched:
    """stdout while `seq` runs: everything as stdout's own, noting a write or a flush its reader has gone for
    (BrokenPipeError) - so main() ends quietly for that pipe's break alone, never for another's. Noted where the write
    fails, as an unbuffered stdout (PYTHONUNBUFFERED, which a Docker image often sets) keeps nothing to fail again at a
    later flush."""

    def __init__(self, stream: Any) -> None:
        self.stream, self.gone = stream, False

    def write(self, text: str) -> int:
        try:
            return self.stream.write(text)
        except BrokenPipeError:
            self.gone = True
            raise

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        try:
            self.stream.flush()
        except BrokenPipeError:
            self.gone = True
            raise

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


def _reader_gone(out: _Watched) -> bool:
    """Whether stdout's reader has gone: a write of the command's that failed so (out.gone), or what stdout still holds
    failing so now - a write straight to its buffer. Where it has, stdout is pointed at os.devnull, so what it still
    holds goes nowhere and Python's own flush as it exits says nothing of it."""
    gone = out.gone
    if not gone:
        try:
            out.stream.flush()
        except BrokenPipeError:
            gone = True
        except (OSError, ValueError, AttributeError):
            pass
    if gone:
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(devnull, out.stream.fileno())
            finally:
                os.close(devnull)
        except (OSError, ValueError, AttributeError):
            pass
    return gone



def _as_printed(stream: Any) -> None:
    """What `sequence` prints written as it is printed, whatever its stdout is. Each line at once: a script's, CI's or a
    pipe's would hold it until it filled, and a command that waits - `sequence gpu logs --follow` - would keep its lines
    from whoever reads them until it ended. A character stdout's encoding has none of as its escape, as Python writes
    stderr: on Windows one sent to a file is cp1252, where a city's name ("İzmir") would end `sequence gpu add` in a
    UnicodeEncodeError with its GPU running. A stream that cannot be set so is left as it is."""
    try:
        want: dict[str, Any] = {} if getattr(stream, "line_buffering", True) else {"line_buffering": True}
        if getattr(stream, "errors", None) == "strict":
            want["errors"] = "backslashreplace"
        if want:
            stream.reconfigure(**want)
    except (AttributeError, ValueError, OSError):
        pass



def _plugin() -> Any:
    """sequence-cloud's commands (the `seq.commands` entry point), or None where it is not installed."""
    return first("seq.commands")


def _main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    plugin = _plugin()
    argv = list(sys.argv[1:] if argv is None else argv)

    argv, command = plugin.split(argv) if plugin is not None else (argv, None)
    args = ap.parse_args(argv)
    if args.cmd == "train":
        args.typed = argv
    if command is not None:
        args.command = command
    if not args.cmd:
        ap.print_help()
        return 2
    group = ap.seq_groups.get(args.cmd)
    if group is not None and not getattr(args, f"{args.cmd}_cmd", None):
        group.print_help()
        return 2

    if args.json and _command(args) != "data show" and not (plugin is not None and plugin.json_ok(args)):
        return _failed(plugin, InvalidRequest(f"`sequence {_command(args)}` has no JSON output"), as_json=True)
    if plugin is not None:
        plugin.prepare(args)
    said = _Said(sys.stdout) if args.json else None
    if said is not None:
        sys.stdout = said
    try:
        own = args.cmd in _OWN or getattr(args, "open_arm", False)

        beside = [getattr(args, flag, None) for flag in ("gpu", "max_usd", "method", "steps", "budget", "online")]
        if args.cmd == "train" and any(said is not None and said is not False for said in beside):
            own = False
            if args.hold_out is not None or args.camera or args.task is not None:
                from seq.train_local import on_the_platform


                on_the_platform(args.hold_out, dict(args.camera or ()), task=args.task)
        return _dispatch(args) if own else plugin.dispatch(args)
    except KeyboardInterrupt as exc:

        print(f"\n{exc}" if str(exc) else "\ncancelled", file=sys.stderr)
        if isinstance(exc, LeftDownloading):
            os._exit(130)
        return 130
    except Exception as exc:


        if "CUDA error: no kernel image is available" in str(exc):
            from seq.torch_fits import unfit

            exc = unfit() or exc
        if isinstance(exc, (SequencesError, SeqAuthoringError)) or getattr(exc, "code", None) == "policy_error":
            return _failed(plugin, exc, _command(args), as_json=said is not None and not said.wrote)
        raise
    finally:
        if said is not None:
            sys.stdout = said.stream


class _Said:
    """stdout while a `sequence --json` command runs, noting whether the command printed on it: stdout holds one JSON
    document - what the command read, or, where it failed before it printed any, its error (_failed) - so a script
    parses it whole; a command that printed what it read and then ends in a refusal (`sequence policy status` of a policy
    whose build failed) keeps that document. Everything else is the stream's own."""

    def __init__(self, stream: Any) -> None:
        self.stream, self.wrote = stream, False

    def write(self, text: str) -> int:
        self.wrote = self.wrote or bool(text)
        return self.stream.write(text)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


def _failed(plugin: Any, exc: BaseException, command: str | None = None, *, as_json: bool = False) -> int:
    """A failed command's report: sequence-cloud's (its commands' own words under a refusal) where it is installed, else
    _report. `as_json`: a `sequence --json` command that printed nothing yet (_Said) - its error is printed on stdout
    first, as the platform's own error body has it (_error_body), so a script reads why it was refused - its details'
    reason - where the report on stderr says it in words."""
    if as_json:
        _print_json(_error_body(exc))
    if plugin is not None:
        return plugin.report(exc, command)
    return _report(exc, command)


def _key_refused(exc: BaseException) -> str | None:
    """What to do about a key the platform refused, with the address it was asked of where a variable names one: a key
    made for another reads as one never made. None for any other failure, a key refused on this machine among them,
    whose own sentence says what to do."""
    if getattr(exc, "code", None) != "unauthenticated" or getattr(exc, "status", None) is None:
        return None
    asked = urlsplit(os.environ.get("SEQUENCES_BASE_URL") or "").hostname
    return ("make a key on your Keys page (https://app.generalsequences.com/keys/) and set SEQUENCES_API_KEY to it"
            + (f"; this one was asked of {asked}, which SEQUENCES_BASE_URL names" if asked else ""))


def _report(exc: BaseException, command: str | None = None, *, titles: dict | None = None, said: Any = (),
            own: str | None = None) -> int:
    """How every failed command ends, on stderr: `error[<code>]: <detail>`, the
    lists the platform named (each under its title where one is known: `titles`; none its sentence already says:
    `said`), a `hint:` line when there is one and another in this CLI's own flags (`own`, sequence-cloud's commands';
    else a refused key's, _key_refused), `request_id:` for a 500 — and the exit code of the code's
    row (1 internal, 2 the request, 3 the key, 4 not there or gone, 5 the state, 6 money, 7 worth retrying), so a script
    tells retry from give up without reading the text. A declaration error is the request's (2).
    Every line goes out as a terminal may be handed it (_printable): what the platform says of a failure - its message,
    its lists, a policy's traceback, its hint - can hold what a policy or its build printed, whose control characters
    would drive the terminal. `sequence --json`'s error body (_failed) is printed as it was read."""
    from sequence_ai._core.error_codes import CODES

    def say(line: str) -> None:

        print(_printable(line), file=sys.stderr)

    code = _code(exc)

    say(f"error[{code}]: {getattr(exc, 'message', None) or exc}")
    for key, items in (getattr(exc, "details", None) or {}).items():
        if key in said:
            continue
        if isinstance(items, list) and all(isinstance(x, (str, int, float)) for x in items):
            if items and key in (titles or {}):
                say(titles[key])
            for x in items:
                say(f"  {x}")
    if getattr(exc, "remote_traceback", None):
        say(exc.remote_traceback.rstrip())
    if getattr(exc, "hint", None):
        say(f"hint: {exc.hint}")
    own = own or _key_refused(exc)
    if own is not None:
        say(f"hint: {own}")
    spec = CODES.get(code)
    if getattr(exc, "request_id", None) and spec is not None and spec.status == 500:
        say(f"request_id: {exc.request_id}")


    return spec.exit_code if spec is not None else 1


def _code(exc: BaseException) -> str:
    """The code a failure reports: its own, a declaration error the request's, anything else internal."""
    return getattr(exc, "code", None) or ("invalid_request" if isinstance(exc, SeqAuthoringError) else "internal")


def _error_body(exc: BaseException) -> dict:
    """A failure as the platform's error body has it - the keys sequence_ai.errors.from_response reads - for
    `sequence --json`: a check of this library's own, which the platform never answered, has no request_id."""
    return {"code": _code(exc), "detail": getattr(exc, "message", None) or str(exc),
            "details": dict(getattr(exc, "details", None) or {}), "hint": getattr(exc, "hint", None),
            "request_id": getattr(exc, "request_id", None), "retryable": bool(getattr(exc, "retryable", False)),
            "retry_after_s": getattr(exc, "retry_after_s", None)}


def _dispatch(args: argparse.Namespace) -> int:
    """One of this file's own commands (_OWN), run."""
    if args.cmd == "init":
        return _cmd_init(args.template, args.dest, args.list_only, args.base_url,
                         no_source=getattr(args, "no_source", False))
    if args.cmd == "serve":
        from seq import serve_local


        folder = _served(args.folder, args.base_url)
        if args.time:
            if args.cfg_parallel or args.pipeline_parallel:
                raise InvalidRequest("--time times the policy in one process: a policy split across processes is "
                                     "timed by sequence serve itself, as it warms up")
            return serve_local.time_acts(folder, args.name, weights=args.weights, base_url=args.base_url,
                                         cuda_graphs=args.cuda_graphs, whole_graph=args.whole_graph,
                                         torch_compile=args.torch_compile, fused_kernels=args.fused_kernels,
                                         tensorrt=args.tensorrt, precision=args.precision, tolerance=args.tolerance)
        return serve_local.serve(folder, args.name, host=args.host, port=args.port, weights=args.weights,
                                 token=args.token, tls=args.tls, base_url=args.base_url, cuda_graphs=args.cuda_graphs,
                                 whole_graph=args.whole_graph, torch_compile=args.torch_compile,
                                 fused_kernels=args.fused_kernels, tensorrt=args.tensorrt, precision=args.precision,
                                 tolerance=args.tolerance, cfg_parallel=args.cfg_parallel,
                                 pipeline_parallel=args.pipeline_parallel)
    if args.cmd == "run":
        from seq.run.command import run

        return run(args.name, args.task, args.base_url, args.record)
    if args.cmd == "record":
        from seq.run.record import record

        return record(args.name, args.many)
    if args.cmd == "train":
        from seq import train_local
        from sequence_ai.engine.train import Stopped

        folder = _served(args.folder, args.base_url, "sequence train")
        try:
            out = train_local.train_folder(folder, args.name, dataset=args.dataset, arm=args.arm,
                                           cameras=dict(args.camera or ()), task=args.task, weights=args.weights,
                                           hold_out=args.hold_out, out=args.out, base_url=args.base_url, prints=True)
        except Stopped as stopped:
            raise Stopped(f"{stopped}\n`{shlex.join(['sequence', *args.typed])}` goes on from there\n"
                          f"`{_serves(args, stopped.out)}` serves it as it is") from None
        print(f"trained: `{_serves(args, out)}` serves it")
        return 0
    if args.cmd == "data":
        return _cmd_data(args)
    if args.cmd == "check":
        from sequence_ai import check

        return check.report(args)
    if args.cmd == "doctor":
        from sequence_ai import doctor

        return doctor.report(args)
    if args.cmd == "skill":
        from seq import skill

        return skill.run(args.everywhere)
    if args.cmd == "arm":
        from seq.arm import check_report

        return check_report(args)
    return _cmd_weights(args)


def _serves(args: argparse.Namespace, out: Any) -> str:
    """The command that serves what `args`, a `sequence train`, wrote in `out`: over the policy's own weights it named,
    which `out` does not hold."""
    from seq.serve_local import part_and_folder
    from sequence_ai.engine.trained import holds

    own = [w for w in args.weights or () if not holds(part_and_folder(w)[1])]
    return shlex.join(["sequence", "serve", args.folder, *(["--name", args.name] if args.name else []),
                       *(word for one in (*own, str(out)) for word in ("--weights", one))])


def _cmd_data(args: argparse.Namespace) -> int:
    """`sequence data show|label|convert|export`: a dataset looked through, its episodes labelled, or one made of
    recordings."""
    if args.data_cmd == "convert":
        from seq import data_convert

        return data_convert.command(args)
    if args.data_cmd == "export":
        from sequence_ai._core import dataset

        dataset.export(args.recordings, args.out, fmt=args.format, fps=args.fps)
        return 0
    from seq import data_local

    if args.data_cmd == "show":
        shown = data_local.data_show(args.folder, say=lambda line: print(line, file=sys.stderr))
        if args.json:
            _print_json(shown)
        else:
            print(_printable("\n".join(data_local.shown_lines(shown))))
        return 0
    chosen = list(dict.fromkeys(data_local.episodes_named(args.episodes)))
    now = list(data_local.data_label(args.folder, chosen, success=args.success).values())
    print(f"{len(chosen):,} episode{'s' * (len(chosen) != 1)} labelled a {'success' if args.success else 'failure'}: "
          f"now {now.count(True):,} succeeded, {now.count(False):,} failed, {now.count(None):,} not labelled")
    return 0


def _command(args: argparse.Namespace) -> str:
    sub = getattr(args, f"{args.cmd}_cmd", None)
    return f"{args.cmd} {sub}" if sub else args.cmd


def _served(given: str, base_url: str | None, command: str = "sequence serve") -> str:
    """
    What `sequence serve <given>` serves, or `sequence train <given>` trains (`command`): the folder or .py file of that name here - or, where there is none and
    the name is a template's (pi05-droid), that template's code as `sequence init` writes it, kept on this
    machine (template_fetch.keep), whose weights `sequence serve` then downloads with your key as it does for any folder.

    In one sentence: a path here, or a name in no template's form → as given → else the template fetched → kept here
    already: its folder → else kept, and its folder.

    WHY a folder here wins: `sequence serve pi05-droid` in the folder `sequence init pi05-droid` made serves what was written and
    perhaps edited there.
    WHY no check of whether it deploys (sequence init's _say_undeployable): serving it here is no deploy.
    WHY no third_party sources (`sequence init --no-source`): they are the upstream's code to read, which its image installs
    from the official package; what serves here is what this machine has installed (requirements-policy.lock).
    """
    from seq import template_fetch
    from seq.loading import inside

    if Path(given).exists() or inside(given) or not template_fetch.names_a_template(given):
        return given
    name = template_fetch.template_name(given, command)
    got = template_fetch.fetch(name, base_url)
    if got is None:
        raise NotFound(f"{given}: no such folder, and no template by that name",
                       hint="sequence init --list shows the templates")
    archive, version = got
    kept = template_fetch.held(name, version) or template_fetch.keep(archive, name, version)
    print(f"{name}: the template's code, in {kept}")
    return str(kept)








def _print_templates(base_url: str | None) -> None:
    """Every template `sequence init` can write, by kind, and the arms of the platform's it can."""
    import textwrap

    from seq import template_arm, template_fetch

    rows = template_fetch.list_remote(base_url)

    rows = [r for r in rows if r.get("kind") == "policy"]
    print("\n".join(template_fetch.lines_by_kind(rows)))
    arms = template_arm.names(base_url)
    if arms:
        print("\narms, each written as a folder to make your own from:")
        print(textwrap.fill(", ".join(arms), width=100, initial_indent="  ", subsequent_indent="  ",
                            break_on_hyphens=False))
    print("\nsequence init <template> [directory]" + ("\nsequence init <arm> <directory>" if arms else ""))



def _cmd_weights(args: argparse.Namespace) -> int:
    """`sequence weights get <template> [--dir DIR]`: each of a template's weights here, from where `sequence serve` of
    it reads them; prints the folder alone - of several, the first's - and on stderr what it downloads and, of several,
    each as NAME=FOLDER."""
    from sequence_ai.base.contract.templates import TEMPLATE_SCHEME

    from seq import serve_local, template_fetch


    given = ("--dir", args.dir) if args.dir else ()
    name = template_fetch.template_name(args.template, "sequence weights get", *given)
    parts = template_fetch.weights_of(name, args.base_url)

    def say(line: str) -> None:
        print(line, file=sys.stderr)

    if not parts:
        say(f"{name} has no weights: there is nothing to download")
        return 0
    here = {}
    for part, uri in parts.items():


        apart = len(parts) > 1 and not uri.startswith(f"{TEMPLATE_SCHEME}{name}@")
        into = Path(args.dir, part) if args.dir and apart else args.dir
        here[part] = serve_local._local(uri, part, api_key=None, base_url=args.base_url, say=say, into=into)
    if len(here) > 1:
        say("\n".join(f"{part}={folder}" for part, folder in here.items()))
    print(next(iter(here.values())))
    return 0



def _closest_template(name: str, base_url: str | None) -> str:
    """The commands a mistyped template or arm's name was likely meant to be, as `sequence init --list` has them, a
    mistyped command's are found - "" where none is close, or the names cannot be had."""
    import difflib

    from seq import template_arm, template_fetch

    try:
        names = [r["name"] for r in template_fetch.list_remote(base_url)] + list(template_arm.names(base_url))
    except SequencesError:
        return ""
    close = difflib.get_close_matches(name, names, n=2, cutoff=0.6)
    return " or ".join(f"`sequence init {m}`" for m in close)


def _cmd_init(template: str | None, dest: str | None, list_only: bool, base_url: str | None, *,
              no_source: bool = False) -> int:
    """`sequence init <template> [directory]`: a template from the platform, unpacked into the directory, with the large upstream sources its image installs unless `--no-source`. `--list`
    shows them all."""
    if list_only or not template:
        _print_templates(base_url)
        return 0 if list_only else 2
    if _init_official(template, dest, base_url, no_source=no_source) is None:
        meant = _closest_template(template, base_url)
        raise NotFound(f"no template named {template!r}" + (f" - did you mean {meant}?" if meant else ""),
                       hint="sequence init --list shows the templates")
    return 0



def _init_official(spec: str, target: str | None, base_url: str | None, *, no_source: bool = False) -> int | None:
    """Fetch the template from the platform and unpack it; None when the platform has no template by that name. With sequence-cloud installed, a policy's version this sequence-ai cannot deploy is said
    (_say_undeployable)."""
    from seq import template_fetch
    from seq.loading import INSTALL_HERE


    name = template_fetch.template_name(spec, "sequence init", *([target] if target else []),
                                        *(["--no-source"] if no_source else []))
    dest = Path(target or name)

    template_fetch.refuse_occupied(dest)
    try:
        got = template_fetch.fetch(name, base_url)
    except NotFound:
        if _init_own_arm(name, dest, base_url):
            return 0
        raise
    if got is None:
        return 0 if _init_own_arm(name, dest, base_url) else None
    archive, version = got


    deploy_name = dest.name
    template_fetch.unpack(archive, dest, template=name, deploy_name=deploy_name)
    entry = template_fetch.entry_of(dest)


    cloud = _plugin() is not None
    if cloud and entry == "policy.py":
        _say_undeployable(name, archive)
    print(f"wrote {dest}/ from the template {name}")
    _init_sources(dest, name, version, base_url, no_source=no_source)
    if entry == "policy.py":
        _init_arm(name, dest, base_url)
    readme = f"{dest}/README.md" if (dest / "README.md").exists() else None
    waits = template_fetch.train_first(name, base_url) if entry == "policy.py" else None
    lerobots = ("deploy the one you trained with LeRobot, from Hugging Face or its folder on this computer: "
                f"sequence deploy {dest} --weights hf://<yours> --gpu auto"
                if entry == "policy.py" and template_fetch.takes_lerobots(dest, entry) else None)
    if waits:

        waits = waits.replace(f"{name} ", f"{dest} ")
        print(f"next: {waits if cloud else waits.removesuffix(' --gpu auto')}")
        if cloud and lerobots:
            print(f"or {lerobots}")
    elif lerobots:
        print(f"next: {lerobots}")
    elif entry == "policy.py":




        client = f"{dest}/client.py" if (dest / "client.py").exists() else None
        after = (f"; on the robot, see {' and '.join(filter(None, (readme, client)))}" if client
                 else f"; see {readme}" if readme else "")


        locks = "\n".join(lock.read_text("utf-8") for lock in dest.glob("requirements*.lock"))
        needs = (f", once you have what its image installs: {INSTALL_HERE}"
                 if re.search(r"^(torch|jax)==", locks, re.M) else "")


        print(f"next: `sequence serve {dest}` serves it from this machine{needs} - a robot on it connects with "
              f'sequence_ai.connect("http://127.0.0.1:8000", token="...") and the token it prints, which waits until '
              f"it can answer; one on another machine as the line it prints says{after}")
        if template_fetch.weights_from_gs(dest, entry):
            print("its weights download with a General Sequences key: sequence serve reads it from SEQUENCES_API_KEY")
        if cloud:

            pick = template_fetch.entry_name(dest, entry)
            flags = template_fetch.deploy_flags(template_fetch.deploy_items(dest)) or ["--gpu", "CARD"]
            print(f"on the General Sequences platform: `sequence deploy {dest}{f' --name {pick}' if pick else ''} "
                  f"{' '.join(flags)}`")
    if entry == "policy.py":
        print("with a coding assistant: `sequence skill` teaches Claude Code, Codex or Cursor to deploy a policy")
    return 0


def _init_own_arm(name: str, dest: Path, base_url: str | None) -> bool:
    """`sequence init so101 my_so101_user`: the platform's arm `name` as the folder an arm of one's own starts from
    (seq.template_arm.write_own), and how a robot connects with it; False where the platform has no arm by that name."""
    from seq import template_arm

    written = template_arm.write_own(name, dest, base_url)
    if written is None:
        return False
    official, mine = written
    here = dest.as_posix() if dest.is_absolute() else f"./{dest.as_posix()}"
    print(f"wrote {dest}/ from the arm {official}" + (f"; its arm.py names it {mine}" if mine else ""))
    readme = " and its README.md says what to change" if (dest / "README.md").exists() else ""
    print(f"next: `sequence arm check {dest}` checks it{readme}")
    print(f'a robot connects with the folder, connect(..., arm="{here}", move=..., limits=...)'
          + (f', or push it (sequence arm push {dest}) and connect with arm="{mine}"' if mine else
             f" - name it your own in its arm.py before a push: the name {official} is the platform's"))
    return True


def _init_arm(template: str, dest: Path, base_url: str | None) -> None:
    """The template's arm beside its policy (seq.template_arm.write), and the two ways a robot connects, said apart: the
    official arm by its name as it is, nothing to push - or, changed, the folder itself or pushed under the folder's
    name. Nothing said for a template the platform keeps no arm for. `sequence arm init --for` is never said here: it is
    for a policy of one's own."""
    from seq import template_arm
    from seq.project_files import ARM_DIR

    written = template_arm.write(template, dest, base_url)
    if written is None:
        return
    official, mine = written
    here = (dest / ARM_DIR).as_posix()
    here = here if dest.is_absolute() else f"./{here}"
    print(f"wrote {dest}/arm/ ({official}, the arm {template} is made for"
          + (f"; its arm.py names it {mine}" if mine else "") + ")")
    print(f'a robot connects with it as it is, nothing to push: connect(..., arm="{official}", move=..., limits=...)')
    print(f'changed it? connect with the folder, arm="{here}"'
          + (f", or push it (sequence arm push {dest}/arm) and connect with arm=\"{mine}\"" if mine else
             f" - name it your own in its arm.py before a push: the name {official} is the platform's"))


def _say_undeployable(name: str, archive: bytes) -> None:
    """
    A warning when this sequence-ai cannot deploy the version `sequence init` writes: the version read as `sequence deploy` reads
    it (template_fetch.check_archive), its refusal said under the warning; nothing when it deploys.

    WHY a warning and nothing written instead: a template has one version, so there is none to write in its place, and
    what is left to say, before a `sequence deploy` finds it out, is that this sequence-ai cannot deploy it.
    """
    from seq import template_fetch
    from sequence_ai._core.transport import _version

    why = template_fetch.check_archive(archive, name)
    if why is None:
        return
    print(f"warning: {name} does not deploy with this sequence-ai ({_version()}). It is refused with:", file=sys.stderr)
    print(f"  {why}", file=sys.stderr)



def _init_sources(dest: Path, name: str, version: str, base_url: str | None, *, no_source: bool) -> None:
    """The large upstream sources a template version's image installs (third_party/SOURCES.json), downloaded into
    third_party/ and checked, so the folder holds what the deployment runs - or, with --no-source, said and left out.
    A download the platform could not serve leaves the folder deployable (the image installs the official package
    either way) and says how to try again; a package unlike what SOURCES.json names is an error."""
    from seq import source, template_fetch
    from sequence_ai.errors import SequencesError

    wanted = source.read_sources(dest)
    if not wanted:
        return
    if no_source:
        names = ", ".join(f"{s.place} ({s.size / 1e6:.0f} MB)" for s in wanted)
        print(f"left out (--no-source): {names} - the image installs it from its official package; `sequence init` "
              "without --no-source downloads the same package to read")
        return
    for s in wanted:
        print(f"downloading {s.place} ({s.size / 1e6:.0f} MB), the source the image installs...", flush=True)
        try:
            got = source.fetch_sources(dest, template=name, version=version, only=s.name,
                                       get=lambda up: template_fetch.source_stream(name, version, up, base_url))
        except source.SourceMismatch:
            raise
        except SequencesError as exc:
            print(f"  could not download it ({exc}); the folder still deploys - the image installs it from its "
                  f"official package - and `sequence init {name} <another directory>` tries again")
            continue
        for done, n in got:
            print(f"  {done.place}: {n / 1e6:.0f} MB, as published (package sha256 "
                  f"{done.package_sha256[:12]}, tree sha256 {done.tree_sha256[:12]})")



if __name__ == "__main__":
    raise SystemExit(main())
