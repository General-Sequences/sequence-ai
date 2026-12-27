# Examples

Start with [`first_action.py`](first_action.py): no account, no key, no GPU. Set `SEQ_SERVE_TOKEN` to a token of your
own in two terminals; run `sequence serve toy-policy` in one and `python examples/first_action.py` in the other. The toy
policy answers one step toward its target.

Then:

- [`quickstart_policy/`](quickstart_policy/) and [`quickstart_robot.py`](quickstart_robot.py): your own policy,
  served and connected to.
- [`training_loop/`](training_loop/): a robot that gets better at its task: it works, what it did is recorded and
  labelled, and its policy is trained on it, round after round. No GPU and no account, in about 2 minutes.
- [`components/`](components/): one runnable file for each component.
- The rest: each file's first lines say what it shows.
