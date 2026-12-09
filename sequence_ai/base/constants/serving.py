"""The platform's serving numbers, defined once here: how long an idle worker stays, how long a start, a line and an act
may take, how a robot's heartbeat and a console's teleop are held, how many robots a copy of a model seats, how many
cards one machine has and why a worker stopped serving - the gateway, the worker and the SDK each kept a copy of these.

"""






IDLE_S = 300

QUEUE_TIMEOUT_S = 120


START_WAIT_S = 600







STARTUP_TIMEOUT_S, STARTUP_TIMEOUT_FACTOR, STARTUP_TIMEOUT_MAX_S = 1800, 3, 18000
REQUEST_TIMEOUT_S, REQUEST_TIMEOUT_FACTOR, REQUEST_TIMEOUT_MAX_S = 300, 10, 3600
EPISODE_IDLE_S, EPISODE_IDLE_FACTOR, EPISODE_IDLE_MAX_S = 300, 3, 86400



HEARTBEAT_WINDOW_S = 2.0


TELEOP_BEAT_S = 0.5
TELEOP_LOST_S = 3.0





MARGIN_MS = 50.0
LOAD_MAX = 0.9
ROUND_TRIP_MS = 100.0
MAX_ROBOTS_PER_COPY = 64




MAX_EPISODE_STATE_BYTES = 16 * 2**20






KM_TO_RTT_MS = 0.02


MACHINE_CARDS = 8




MAX_WARM_WORKERS = 256




MAX_ROBOTS = MAX_WARM_WORKERS * MAX_ROBOTS_PER_COPY



MAX_SOURCE_TREE_BYTES = 64 * 1024 * 1024




DEATH_CAUSES = ("gpu_out_of_memory", "host_out_of_memory", "crashed", "hung", "group_member_lost", "load_failed")
