"""The first action - no account, no key, no GPU: the toy policy served on this machine, and one step of a robot's.

    export SEQ_SERVE_TOKEN=my-token_user    # in both terminals: the token the server asks for, and the robot sends
    sequence serve toy-policy               # in one: "serving toy-policy on port 8000"
    python examples/first_action.py         # in the other: {'actions': [[0.1]]}

With no SEQ_SERVE_TOKEN the server makes a token and prints it, for connect(url, token="...").

The toy policy reads where the arm is and where it should go, {"state": [x], "target": [t]}, and answers one step
toward the target as a chunk of one row, {"actions": [[dx]]}. Names ending in _user are yours to change.
"""
import sequence_ai

# its token: $SEQ_SERVE_TOKEN; connect() waits until the policy can answer, before the robot looks
with sequence_ai.connect("http://127.0.0.1:8000") as policy_user:
    policy_user.observe({"state": [0.0], "target": [0.5]})   # where the arm is, and where it should go
    print(policy_user.act())                                   # {'actions': [[0.1]]}: one step toward the target
