"""Numeric limits the SDK, the gateway and the worker share, defined once here so one bound is enforced everywhere."""





MAX_STREAM_FRAMES = 1024
MAX_STREAM_BYTES = 64 * 1024 * 1024
MAX_WORKER_STREAM_BYTES = 1024 * 1024 * 1024
STREAM_WAIT_S = 3.0



MAX_WORKER_BLOCK_BYTES = 512 * 1024 * 1024







MAX_POST_BYTES = 2 * MAX_STREAM_BYTES
MAX_POST_ITEMS = 4096


MAX_TRAINING_TASK_CHARS = 500
