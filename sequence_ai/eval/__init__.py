# SPDX-FileCopyrightText: Copyright (c) 2026 General Sequences Company
# SPDX-License-Identifier: Apache-2.0
"""
Evaluating a policy in simulation, the open part: the tasks an eval can run and the suites that gather them
(sequence_ai.eval.tasks, `python -m sequence_ai.eval.tasks ls` and `show`), read without any simulator installed; the
engines that run them (sequence_ai.eval.engines: LIBERO on MuJoCo), and the arms they run them with
(sequence_ai.eval.embodiments); an episode's timeline, which observations reach the policy before each act and which
row each step plays, as on GS's platform (sequence_ai.eval.timeline).
"""
