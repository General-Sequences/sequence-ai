# What is open source, and what does General Sequences host?

SequenceLink's data plane is open source: the code on the path between a robot and its GPU, which is the policy server
on the GPU, the robot's connection to it, and the components of both, is in this repository under Apache-2.0. It is
the same code wherever the GPU comes from: your own, one rented from General Sequences, or a hosted deployment. The
control plane is General Sequences' hosted service and is not open source: finding a GPU near your robot, starting and
stopping machines, accounts and billing, and building and serving a hosted policy.

## Open source

Everything a robot and its GPU run, and what a policy is written with:

- **On the GPU:** `sequence serve` and the `@sequence_ai.policy` decorators a policy is written with, and the inference
  components the server uses, which a server of your own can use as well: `cuda_graphs`, `batcher` and `slack`, with
  `replicas` beside them (`sequence_ai/engine/`).
- **On the robot, and between the two:** `sequence_ai.connect()` and the network components on each end
  (`sequence_ai/network/`), and the robot's arm, run in its own process: from a folder of the robot's,
  `connect(..., arm="./my_policy_user/arm")`, with no account (`sequence_ai/arms/`).
- **A policy and an official template, on your own GPU:** the decorators a policy is written with, and `sequence init`,
  `sequence serve` and `sequence weights get`, which run an official template where you choose.
- **Training:** `sequence train`, which [trains a policy on your own data](how-do-i-train-a-policy-on-my-own-data.md)
  on a machine of yours, by the `@sequence_ai.loss`, `@sequence_ai.optimizer` and `@sequence_ai.lora` on its class.
- **Datasets:** `connect(record=)`, which records a robot as a LeRobot dataset on its own disk;
  `python -m sequence_ai.network.record`, which saves the robots' steps from your own policy server, and
  `sequence data export`, which makes a LeRobot dataset of what it saved. `sequence data show` says what a dataset
  holds, and `sequence data label` labels its episodes successes or failures.
- **Language models:** `sequence_ai.chat(server=...)`, at a server of your choosing with your own key, or at one of
  your own.
- **Checking and measuring:** `python -m sequence_ai.check`, which says which defaults are on between a robot and its
  server, and `bench/`, which measures what a pause, a ping and a camera stream cost on your link.

A hosted deployment runs the same code: the robot's side of the connection is the same `connect()`, and the GPU's side
is the same server.

## Hosted by General Sequences

What decides where a policy runs, and what it costs:

- **A GPU near your robot.** The closest GPU available to a place you give. How it is chosen is the service's.
- **Machines.** Starting, stopping and billing the GPUs you rent or deploy on.
- **Hosted deployments.** The same policy folder built and served for you, scaled.
- **Hosted training.** The same `sequence train`, with `--gpu`, on a card there.
- **Your account.** Keys, limits and billing.

The service's client, `sequence-cloud`, is not in this package: it has the section below.
[generalsequences.com/docs](https://generalsequences.com/docs/) covers the service.

## sequence-cloud, the service's client

`sequence-cloud` is General Sequences' client for its hosted service. It is not open source: it is published on PyPI
under a proprietary license, the LICENSE it carries, and is not in this repository.

`pip install sequence-ai` installs it with sequence-ai on every machine one of its wheels is built for: CPython 3.10
or later on macOS, Linux x86_64 and aarch64 with glibc 2.28 or musl 1.2 or newer, and Windows AMD64. Elsewhere
sequence-ai is installed alone, and `sequence doctor` says which this machine is, except on an older Linux, where Python
3.10 or later gets an old release of it ([what do I install](faq.md#what-do-i-install)).

It adds what is called by a name on the platform:

- `sequence_ai.connect("my_policy_user")`, a hosted deployment by its name.
- `sequence_ai.models()`, `chat()` with a model the platform serves, and `decide()`.
- `sequence_ai.account()`, `gpus()`, `billing()`, `usage()` and `fleet()`.
- The platform's commands - `sequence deploy`, `sequence train --gpu`, `sequence policy ...`, `sequence gpu ...` and the
  others `sequence --help` lists with it installed - and their functions, such as `sequence_ai.deploy()`.

What is called at an address of your own is sequence-ai's, on any machine: `connect("http://...", token="...")`,
`chat(server=...)` and `sequence serve`. So is an arm by its name, `connect("http://...", token="...",
arm="my_arm_user")`: one you pushed is downloaded from the platform with your key, one of the platform's own with none.

**One version for both.** The two are released together under one version, and each requires the other's: sequence-ai
X.Y.Z requires `sequence-cloud~=X.Y.Z`, and sequence-cloud X.Y.Z requires `sequence-ai~=X.Y.Z`, so pip installs and
upgrades them together.

**Only the open part.** Either of these leaves sequence-ai without sequence-cloud. Its own parts all work, and a name
of the platform's says it is sequence-cloud's:

- In a fork of this repository, delete the `sequence-cloud` line from `dependencies` in `pyproject.toml` before you
  install it.
- After `pip install sequence-ai`, run `pip uninstall sequence-cloud`. A later `pip install -U sequence-ai` installs it
  again.

## On the robot, only what `connect()` is given changes

```python
import sequence_ai

# your own GPU, or one rented from General Sequences
policy_user = sequence_ai.connect("http://your-gpu:8000", token="...")
policy_user = sequence_ai.connect("my_policy_user")       # a hosted deployment, by its name, with sequence-cloud
```

## Versions

The version is `MAJOR.MINOR.PATCH`, after [Semantic Versioning](https://semver.org). Before 1.0, a minor version may
change or remove an interface, and the CHANGELOG lists each under Changed or Removed. A patch version changes no
interface.

**The hosted platform may need a newer client.** When the service stops accepting an older `sequence-ai`, the entry
of the version it needs starts with "Upgrade to X.Y.Z, as the platform refuses older versions". Your own
`sequence serve` and `connect()` are not held to it.

[RELEASING.md](https://github.com/General-Sequences/sequence-ai/blob/main/RELEASING.md) has what a release is: one
commit, its tag, the package on PyPI and a GitHub release.
