"""Numeric limits the contract shares with the gateway, defined once here so one bound is enforced everywhere
rather than drifting between `EvalRequest`, the benchmark register body and the gateway's own routes.
"""



MAX_ENVS = 65536




MAX_CPU_CORES = 64



DEFAULT_CPU_CORES = 16



MAX_USD = 100_000



TASK_DESCRIPTION_MAX = 300






MAX_STREAM_FRAMES = 1024
MAX_STREAM_BYTES = 64 * 1024 * 1024
MAX_WORKER_STREAM_BYTES = 1024 * 1024 * 1024
STREAM_WAIT_S = 3.0



MAX_WORKER_BLOCK_BYTES = 512 * 1024 * 1024
