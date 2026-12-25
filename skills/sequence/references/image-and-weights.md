# The image and the weights

## The image

Each call is one step, built in the order you write them.

| You need | Write |
|---|---|
| a Python | `sequence_ai.Image.debian_slim(python="3.12")`: 3.10, 3.11 (if you name none), 3.12 or 3.13 |
| system packages | `.apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")` |
| Python packages | `.uv_pip_install("torch==<version>", "einops>=0.8")`. There is no `pip_install` |
| what a README installs with `pip install -e ".[extra]"` | clone it into `/opt/<repo>`, then `.uv_pip_install("-e /opt/<repo>[extra]")` |
| any other command | `.run_commands("...")`, which has the internet |
| an environment variable | `.env({"NAME": "value"})`, never a secret |
| the project's own lock, or its Dockerfile | `sequence_ai.Image.from_project()`, or `sequence_ai.Image.from_dockerfile("Dockerfile")` |

- **One `uv_pip_install` for all the Python packages.** A later one that needs another version of a package an earlier
  one installed fails the build.
- **Write `torch==<version>`, the version the repository pins, with no `+cu...`.** Not a version from an example: the
  packages it needs may refuse it. The platform installs the CUDA build the card runs. You need no CUDA base.
- **Pin the versions the README was run with.** A range takes the newest there is today.
- **`flash-attn`, `causal-conv1d` and `mamba-ssm`** install from their own prebuilt wheels. Where none fits your torch,
  the dry run says so: take the torch the README names, or load the model with `attn_implementation="sdpa"`.

## Code that is not public, or changed here

A clone gets only what is pushed to a public host. Before you write one, see that `git status --short` prints nothing
and `git branch -r --contains HEAD` names a branch. If not, deploy the repository itself: put `seq_policy.py` at its
top and run `sequence deploy .` there. Its folders import as they do from its top, and `uv_pip_install` installs what
they need; for a `src/` layout, put that folder on `sys.path` first. Name what the policy does not read in a
`.seqignore` beside it, in gitignore's form (`data/`, `*.mp4`): a deploy takes 64 MiB, and 8 MiB compressed.

## The weights

| They are | Write |
|---|---|
| on Hugging Face | `weights="hf://<org>/<model>@<commit>"`, or `...@<commit>/<folder>` for a part of it |
| in two or more repositories | `weights={"policy": "hf://...", "vlm": "hf://..."}`, `init={"policy_dir": "{weights.policy}", "vlm_dir": "{weights.vlm}"}` |
| on this machine | `sequence volume put <volume> <folder>` once, then `weights=sequence_ai.Volume.from_name("<volume>")` |
| private or gated | `weights="hf://..."` with no secret at first: the dry run says what it needs (below) |
| nowhere: the policy has none | leave out `weights=` and `init=` |

An `https://` or a bucket address is not taken: upload the files with `sequence volume put`. Write to `/tmp`, never into
the weights' folder.

A private or gated repo: declare no secret, and run the dry run. Some gated models the platform copies for the user,
with no token of theirs: the dry run names each with its license, which the user follows in using it - tell them. For
any other it says what to do: the user accepts the repo's terms on Hugging Face, runs
`sequence secret set hf --env HF_TOKEN` and types the token there; then add
`secrets=[sequence_ai.Secret.from_name("hf")]`.

## Code that downloads as it loads

A download in `__init__` runs again each time a worker starts: minutes for a robot that waits, and refused by Hugging
Face when many machines share an address. Find them all:

```bash
grep -rnE "from_pretrained|hf_hub_download|snapshot_download|load_url" <the code it imports>
```

Name each repository as a part of `weights=`. Where the code takes a folder in place of the name, give it that part's.
Where it takes a name alone, let it find the part in Hugging Face's cache. Add to the image
`.env({"HF_HUB_CACHE": "/tmp/hub", "HF_HUB_OFFLINE": "1"})`, and to the policy:

```python
def hub_cache_user(repo_user, folder_user):
    """Code that loads repo_user from Hugging Face finds it in folder_user, and downloads nothing."""
    import os
    import pathlib
    cache_user = pathlib.Path(os.environ["HF_HUB_CACHE"], "models--" + repo_user.replace("/", "--"))
    (cache_user / "refs").mkdir(parents=True, exist_ok=True)
    (cache_user / "refs" / "main").write_text("copied")
    (cache_user / "snapshots").mkdir(exist_ok=True)
    if not (cache_user / "snapshots" / "copied").exists():
        (cache_user / "snapshots" / "copied").symlink_to(folder_user)
```

Call it first in `__init__`: `hub_cache_user("<org>/<backbone>", vlm_dir)`. What comes from another site, fetch as the
image builds, in `.run_commands(...)`.

## The card and the memory

- The check on the GPU says how much of the card's memory one copy held. If it runs out, deploy again with the next
  larger card; if it held half, with a smaller one. Another card is another price: ask first.
- A build that runs out of the machine's own memory as it loads: `--memory 48`, or load straight onto the card
  (`safetensors.torch.load_file(path, device="cuda")`, `torch.load(path, mmap=True)`).
- A model slow to load is often slow to build, not to read. Build it inside transformers' `no_init_weights()`: every
  random number it starts from is overwritten by the checkpoint anyway.
