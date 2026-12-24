# Train it on the user's data

`sequence train <folder> --dataset <dataset>` trains the same class on this machine, by a loss and an optimizer you add
to `seq_policy.py`, on a LeRobot dataset. It costs nothing, and takes this machine's GPU for hours: ask before the long
run.

Call the repository's own loss, with its own preprocessing, as `infer` calls its model. Find these in its training code
and its config, and show the user each with file and line:

| Find | Look at |
|---|---|
| the loss of a batch | the training script: `compute_loss`, `forward`, `model(**batch)` |
| the weights it trains | frozen parts; a LoRA's rank and target modules |
| the optimizer | its kind, `lr`, `weight_decay`, the warmup or schedule, `max_grad_norm` |
| the size of a run | the steps and the batch size |
| what it normalizes by | a statistics file made of the dataset: `@seq.stats` below |

```python
    @seq.lora(rank=16, whole="action_head")        # leave the line out to train every weight
    @seq.loss(steps=20_000, batch_size=64)
    def loss_user(self, obs: "dict[str, torch.Tensor]", actions, mask):
        off_user = self.model_user.loss_user(obs["observation.images.top"], obs["observation.state"], actions)
        return (off_user * mask).sum() / mask.sum()                # a number for each step: the padding is left out

    @seq.optimizer(clip_norm=1.0)
    def optimizer_user(self, params):              # may also take steps, and return several and their schedulers
        import torch
        return torch.optim.AdamW(params, lr=1e-4)

    @seq.stats                                     # only for a policy that normalizes by the data
    def stats_user(self, stats):                   # {"actions": {"mean", "std", "min", "max", "q01", "q99"}, ...}
        self.norm_user = stats
```

- **`obs` is a batch**: each array with one more axis in front, text a list. The annotation has the arrays come as torch
  tensors on the GPU, pictures `[batch, height, width, 3]` uint8. Its names are the dataset's, `observation.state`,
  `observation.images.top`, `task`: `infer` reads the same, and the robot sends the same.
- **`actions`** is a tensor too, `[batch, action_chunk_valid_len, numbers]`, and `mask` is False past an episode's end.
  A model that answers more rows than are played: `action_chunk_len=` in `@seq.loss`.
- **The dataset's `fps` is a whole multiple of `hz`**, and its version v3.0 or v2.1. `--dataset` repeats.
- **A dataset in the robot's own units**, a teleoperated recording or a public one, needs `--arm ./arm`: the arm's
  `recorded(self, row)` returns `(raw, native)`, the frame as `observation` takes it and its action as the policy
  answers it, `[[...]]`. A dataset exported from the robot's own runs is in the policy's units already.
- **Failures are left out** where the dataset labels them, unless the loss takes `success`, one a frame. To label them:
  `sequence data label <dataset> 3 7 12-20 --failed`, and the others with `--success`.
- **Keep it in the constructor** if only training needs it: `def __init__(self, weights_dir, *, training=False)`.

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

Every option is at https://generalsequences.com/docs/open-source/how-do-i-train-a-policy-on-my-own-data/.
