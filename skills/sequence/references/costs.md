# What it costs, and how to stop it

## What is billed

| | Billed |
|---|---|
| `sequence deploy` | the machine that builds and checks it, by the second, whether it ends ready or failed |
| a robot connected, your own test among them | one worker, from its machine's start until 5 minutes after the last robot leaves, and a GPU for 60 seconds at least (5 minutes on some H100 machines) |
| nobody connected | nothing |
| a training with `--gpu` | its machine, from when it is on until the training ends; nothing while it waits for a card |
| kept, while the deployment exists | its copy of the weights and its image: $0.12 per GB a month, past the account's first 100 GB |

Free: `--dry-run`, `sequence serve`, and every command that only reads (`policy ls`, `status`, `logs`, `gpus`, `usage`).

Quote a price from the dry run's `estimate:` line or from `sequence gpus`, never from memory: prices change. It is the
card's, an hour; CPU and memory are billed on top, at the prices `sequence gpus` prints.

## Keep it small

- `sequence deploy ... --timeout 1800` has the platform stop a build that is still going after 30 minutes.
- `with sequence_ai.connect(...)` disconnects when the block ends. A program that hangs keeps a worker, billed.
- Offer the user a limit: `sequence policy set <name> budget.monthly_usd=20` stops the deployment within minutes of
  reaching it. `sequence policy set <name> idle_timeout=60` ends a worker a minute after its last robot, not five.
- `--min-workers`, `--buffer-workers`, warm hours and `sequence gpu add` are billed with no robot connected. Use one
  only if the user asks for it, with its price said.

## Stop it, and start it again

| To | Run |
|---|---|
| stop it now, its workers and any build | `sequence policy stop <name>` |
| let robots connect again | `sequence policy start <name>` |
| run the new code | `sequence deploy <folder> --name <name> --gpu <card>`: it is rebuilt in place |
| run it on another card | the same, with another `--gpu` |
| stop a training, and keep what it has learned | `sequence training stop <name>-v1` |
| give a training that still waits for its first card another | `sequence training gpu <name>-v1 <card>`; with no card, it says about how many hours and dollars each takes |
| delete it for good, its builds and its weights' copy with it | `sequence policy rm <name>`, which asks first. Add `--yes` only if the user told you to delete it |
| delete a training that is over, its checkpoint and its log with it | `sequence training rm <name>-v1`, which asks first; what it learned stays, the volume `<name>-v1`. Add `--yes` only if the user told you to delete it |

## Leave nothing running

Before you finish, and whenever the user asks what is running:

```bash
sequence policy ls
sequence gpu ls
sequence training ls
sequence usage --since 1d --group deployment
```

`policy ls` should say `scaled to zero`, `start failed` or `stopped`, for what nobody uses; `gpu ls` and `training ls`
should have nothing going that you did not mean to leave. Never stop or delete what you did not start.

## When money is the error

Billing is prepaid: the user adds credit, from $5, and what they use is taken from their balance by the second. When
their balance reaches $0, their GPUs shut down and new work is refused; a robot in the middle of an episode finishes it
first, for at most 15 minutes, and then stops. A GPU starts, new or reopened, only when their balance covers an hour of it
and of each machine already running. Credit they add is not refunded.

| It says | The user |
|---|---|
| `insufficient_credit` | adds credit on the console's Billing page: their balance cannot pay for this. With no credit card on their account, the message says one added there gets them $5 of free credit every month. Or run it on a GPU of their own: `sequence serve <folder>`. The same code says the account's daily cap is reached, which resets at 00:00 UTC, or a key's own credit limit is: the message says which |
| `card_required` | is on a contract: replaces the card on file with a credit card on the console's Billing page |
| `budget_exhausted` | set that budget: raises it, or removes it with `budget.monthly_usd=` |
