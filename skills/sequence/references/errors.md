# Errors, and what to do

A `sequence` command that fails prints `error[<code>]: ...` and ends with a number. Only 7 is worth trying again as it
is. After a 7 from `sequence deploy`, run `sequence policy status <name>` first: the deploy may have been taken.

| Exit | Means |
|---|---|
| 2 | the request, or `seq_policy.py`, is wrong: the message says where |
| 3 | no key, or a wrong one: the user sets `SEQUENCES_API_KEY` |
| 4 | nothing has that name |
| 5 | the deployment failed, is stopped, or is being built: `sequence policy status <name>` |
| 6 | money: the balance cannot pay for this - the user adds credit on the console's Billing page - or a deployment's budget, the account's daily cap or a key's credit limit is reached. The message says which |
| 7 | not now: no GPU free yet, or no answer in time |

## Before the build

| It says | Do |
|---|---|
| `imports 'torch', which is not installed here` | move the import into the method that uses it |
| `an earlier step of this image installed ..., and this step needs another version` | put both in one `uv_pip_install` |
| `a package it asks for does not run on Python 3.11` | `sequence_ai.Image.debian_slim(python="3.12")` |
| `too large to upload with a deploy` | a folder of its own for the policy, or a `.seqignore` |
| `holds no class decorated @policy` | deploy the folder `seq_policy.py` is in |
| `holds 2 classes to deploy` | `--name`, or move the other out of the folder |

## In the build, or its check

The check loads the policy on the card and plays its `@sequence_ai.sample` episode. `sequence policy logs <name>
--build` has the traceback.

| It says | Do |
|---|---|
| `couldn't connect to 'https://huggingface.co'`, a 401 or a 429 from it | name that repository in `weights=`: [image-and-weights.md](image-and-weights.md#code-that-downloads-as-it-loads) |
| `No such file or directory` under the model's own package | install it as its README does, `"-e /opt/<repo>"`: a plain install leaves data files out |
| `libGL.so.1`, `libgthread-2.0.so.0` | `.apt_install("libgl1", "libglib2.0-0")` |
| `CUDA out of memory` | load the model in bfloat16, as the repository does, else a larger card |
| `out of host memory` | `--memory 48`, or load straight onto the card |
| `no kernel image is available` | write `torch==<version>` with no `+cu...` |
| `call 2 of 4 of its sample episode ... failed` | `infer` raised on your own sample: [policy.md](policy.md#check-its-answer) |
| a write into the weights' folder is refused | write under `/tmp` |

## On the robot

| It says | Do |
|---|---|
| nothing, for minutes | its worker is starting: the first robot waits 1 to 3 minutes, more for a large model |
| `is not available right now` | no card of that kind is free. A robot waits for one by itself, not billed |
| `KeyError`, or another of Python's own | `infer` raised it: the robot's keys are not the ones it reads. `sequence policy logs <name>` has the traceback |
| `no_observation` | `observe()` before the first `act()` |
| `PolicyError` | the policy's code raised something of its own: the same log |
| the arm moves, and wrongly | no error will say: [policy.md](policy.md#check-its-answer) |
| the arm stops between answers | answers take longer than the rows left to play: `sequence policy status <name>` says by how much |

If an error is none of these, show it to the user whole, with its `request_id` if it has one.
