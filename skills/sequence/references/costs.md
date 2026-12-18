# What it costs, and how to stop it

## What is billed

| | Billed |
|---|---|
| `sequence deploy` | the machine that builds and checks it, by the second, whether it ends ready or failed |
| a robot connected, your own test among them | one worker, from its machine's start until 5 minutes after the last robot leaves, and a GPU for 60 seconds at least |
| nobody connected | nothing |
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
| delete it for good, its builds and its weights' copy with it | `sequence policy rm <name>`, which asks first. Add `--yes` only if the user told you to delete it |

## Leave nothing running

Before you finish, and whenever the user asks what is running:

```bash
sequence policy ls
sequence gpu ls
sequence usage --since 1d --group deployment
```

`policy ls` should say `scaled to zero`, or `stopped`, for what nobody uses; `gpu ls` should have nothing you did not
mean to keep. Never stop or delete what you did not start.

## When money is the error

| It says | The user |
|---|---|
| `card_required` | adds a credit card on the console's Billing page. Their free credit is still spent first. Or run it on a GPU of their own: `sequence serve <folder>` |
| `insufficient_credit` | is at this month's limit, or owes a bill: the message says which, and when it resets |
| `budget_exhausted` | set that budget: raises it, or removes it with `budget.monthly_usd=` |
