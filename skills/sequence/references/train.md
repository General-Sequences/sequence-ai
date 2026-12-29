# Train it on the user's data

`sequence train <folder> --dataset <dataset>` trains the same class on this machine, by a loss and an optimizer you add
to `seq_policy.py`, on a LeRobot dataset. On the user's own machine it costs nothing; on a GPU they added, its hours are
billed until it is removed. It takes the GPU for hours: ask before the long run.

Some official templates have their loss already. `act` learns one task on any robot arm: `sequence init act <folder>`,
then `sequence train <folder> --dataset <dataset>`. molmoact2-so101 (an SO-100 or SO-101 arm), molmoact2-droid,
gr00t-droid, pi05-droid and pi05-droid-qwen (a Franka Panda with DROID's cameras), and molmoact2-yam (two YAM arms) are
trained the same way, with the arm of their folder: `--arm ./<folder>/arm`. For any other policy:

Call the repository's own loss, with its own preprocessing, as `infer` calls its model. Find these in its training code
and its config, and show the user each with file and line:

| Find | Look at |
|---|---|
| the loss of a batch | the training script: `compute_loss`, `forward`, `model(**batch)` |
| the weights it trains | frozen parts; a LoRA's rank and target modules |
| the optimizer | its kind, `lr`, `weight_decay`, the warmup or schedule, `max_grad_norm` |
| the size of a run | the steps and the batch size |
| what it normalizes by | a statistics file made of the dataset: `@sequence_ai.stats` below; where it learns relative actions, or deltas, `stats["relative_actions"]["observation.state"]`, or `relative_actions_by_step` where each step has its own |

```python
    @sequence_ai.lora(rank=16, whole="action_head")  # leave the line out to train every weight
    @sequence_ai.loss(steps=20_000, batch_size=64)
    def loss_user(self, obs: "dict[str, torch.Tensor]", actions, mask):
        off_user = self.model_user.loss_user(obs["observation.images.top"], obs["observation.state"], actions)
        return (off_user * mask).sum() / mask.sum()                # a number for each step: the padding is left out

    @sequence_ai.optimizer(clip_norm=1.0)
    def optimizer_user(self, params):              # may also take steps, and return several and their schedulers
        import torch
        return torch.optim.AdamW(params, lr=1e-4)

    @sequence_ai.stats                             # only for a policy that normalizes by the data
    def stats_user(self, stats):                   # {"actions": {"mean", "std", "min", "max", "q01", "q99"}, ...}
        self.norm_user = stats
```

- **`obs` is a batch**: each array with one more axis in front, text a list. The annotation has the arrays come as torch
  tensors on the GPU, pictures `[batch, height, width, 3]` uint8. Its names are the dataset's, `observation.state`,
  `observation.images.top`, `task`: `infer` reads the same, and the robot sends the same.
- **`actions`** is a tensor too, `[batch, action_chunk_valid_len, numbers]`, and `mask` is False past an episode's end.
  More rows than are played: `action_chunk_len=` in `@sequence_ai.loss`; earlier frames, `observation_offsets=(-5, 0)`.
- **A column of the dataset**, such as a reward the user added, is one more argument of the loss, by its name and with
  no default: `def loss_user(self, obs, actions, mask, advantage)`, `[batch, steps]`; `reward` is also `next.reward`.
- **The dataset's `fps` is a whole multiple of `hz`**, and its version v3.0 or v2.1. `--dataset` repeats.
- **Where the dataset's `task` is not what the robot will send**, `--task "fold the towel"` is learned in its place.
- **A dataset in the robot's own units**, a teleoperated recording or a public one, needs `--arm ./arm`: the arm's
  `recorded(self, row)` returns `(raw, native)`, the frame as `observation` takes it and its action as the policy
  answers it, `[[...]]`. A dataset exported from the robot's own runs is in the policy's units already.
- **What the robot recorded with its arm**, `connect(arm="./arm", record="./runs_user")`, needs `--arm ./arm` too, and
  no `recorded`. If the run asks for `answered(self, command, state)`, write it in `arm.py`: it returns the policy's
  answer, `[[...]]`, behind `command`, one step of `action`'s.
- **Where a person took over**, as `connect(record=)` records it, only the steps from which they drove a whole chunk are
  learned, unless the loss takes `intervention`, `[batch, steps]`, or `success`.
- **Where `sequence data show <dataset>` says that episodes begin with the robot standing still**, a policy can learn to
  stand: `skip_idle_start=True` in `@sequence_ai.loss` leaves those steps out.
- **Failures are left out** where the dataset labels them, unless the loss takes `success`, one a frame. To label them:
  `sequence data label <dataset> 3 7 12-20 --failed`, and the others with `--success`.
- **To test it on episodes it did not learn from**, `--hold-out 5` keeps 5 out, and the run ends with how far each number
  of the policy's actions is from what was done in them, before the training and after it. It shows a training that went
  wrong, not how often the robot finishes the task. It takes the GPU a few minutes more.
- **To let the user see it**, `sequence volume put <volume> hf://<org>/<repo>`, or a folder in its place, keeps it on
  the platform, its episodes played at https://app.generalsequences.com/datasets/. Storage past 100 GB is billed.
- **Where its training step is not one batch and one step of the optimizer** - gradients added up over batches, a critic
  and an actor in turn, a target network, an EMA -, write it: `@sequence_ai.step` on `def step_user(self, batches,
  optimizers)`. `self.loss_user(**next(batches))` is the next batch's loss, `backward()` and `optimizers.step()` are
  yours, and it returns the loss. Clip there, with no `clip_norm=`. Keep an EMA or a target network as a module or a
  buffer, made whether or not `training` is True: a tensor in a list is not there where the policy serves.
- **Keep it in the constructor** if only training needs it: `def __init__(self, weights_dir, *, training=False)`.
- **A policy that answers in JAX**, or in anything but torch, holds a torch module of the same model where `training` is
  True, and takes what that one learned by `@sequence_ai.trained`, `def trained_user(self, changed)`: for each
  `name_user, change_user` of `changed.items()`, its own array of that name becomes `change_user(array_user)`, the axes
  in the torch module's order. Hand its `jax.jit` functions the weights as an argument: one that reads them itself keeps
  those of its first call.

```bash
pip install 'sequence-ai[train]' torch
# what it holds, and the episodes that cannot be trained on
sequence data show hf://<org>/<repo>
# with steps=20 in the class: the loss is a number, and the memory holds
sequence train <folder> --dataset hf://<org>/<repo> --out ./tried_user
# with the real steps, once the user has said yes
sequence train <folder> --dataset hf://<org>/<repo> --out ./trained_user
sequence serve <folder> --weights ./trained_user
```

A run that was stopped goes on when the same command is run again, and what it had learned by then can be served or
deployed as it is. With `--weights ./trained_user` and another `--out`, the next one begins from it. To deploy it:

```bash
sequence volume put <name>-trained ./trained_user
sequence deploy <folder> --weights <name>-trained --gpu <card>
```

## On the platform instead

Where this machine has no GPU that holds it, the same command with `--gpu` trains it on the platform. That costs
money: end your turn with the card, its price in `sequence gpus`, CPU and memory billed on top, and the most it may
spend, and wait for a yes.

```bash
sequence volume put <volume> ./demos_user
sequence train <folder> --dataset <volume> --gpu <card> --max-usd 20
# what it learned is the volume <name>-v1, the next one's <name>-v2
sequence deploy <folder> --weights <name>-v1 --gpu <card>
```

For an official template, as it is or with only its steps changed, `--gpu auto` picks the card: of the cards that can be
had now, the fastest of those that cost at most a fifth, or $0.25, more than the cheapest. As it begins, the command
says which card, and about how many hours and dollars the whole training takes: tell the user. Of any policy,
`--method lora|full|auto` and `--steps <n>|auto`, with `--gpu` alone, train it another way than its code says: `full` is
all of its weights, and `auto` the platform's choice, more steps for a dataset an official template's do not see once.
`--budget 20`, in place of `--steps`, trains for as many as $20 pays for. `--online` deploys what it learned.

Run the training in the background: it is followed for hours, and one whose command is ended goes on, and is billed.
`sequence training status <name>-v1` says its step and cost; `stop <name>-v1` stops it and keeps what it learned.

Every option is at https://generalsequences.com/docs/open-source/how-do-i-train-a-policy-on-my-own-data/.
