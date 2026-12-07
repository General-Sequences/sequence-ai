"""The cards a benchmark machine may run on, defined once here: the SDK refuses any other before a benchmark registers
(and `seq validate` offline, so the list is a constant, not a read), the gateway at registration and at an eval, and
the harness at the machine it starts - one list where each kept its own.


A benchmark runs on an L4 or an RTX-PRO-6000, the two cards the platform renders on, and nowhere else: a T4 or an A100
is refused by name, never moved to another card. Every card draws with EGL and Vulkan on its GPU, so a benchmark picks
by price, speed and memory; one that names a card simulates on it (registration checks). CPU physics is the author's
explicit choice, gpu="cpu": CPU machines, one environment per core
.



A policy's worker runs on one of POLICY_GPUS, the cards the platform offers a policy, by the names the platform gives
them: the help of a deploy's --gpu says them, and the platform's price list is held to them.

A deployment's or a benchmark's driver is named here too, beside its card: DRIVER.
"""
import re

BENCHMARK_GPUS = ("L4", "RTX-PRO-6000")

DEFAULT_BENCHMARK_GPU = "L4"

BENCHMARK_CPU = "cpu"









POLICY_GPUS = ("A100", "A100-40GB", "H100", "L4", "RTX-PRO-6000")






DRIVER = r"^[1-9][0-9]{2}$"


def driver_major(version: str | None) -> str | None:
    """The major version of a driver as nvidia-smi says it ("580.178.04" -> "580"); None for anything that is not one."""
    head = (version or "").strip().split(".", 1)[0]
    return head if re.fullmatch(DRIVER, head) else None


def check_driver(driver: str | None, card: str | None) -> None:
    """A driver is a GPU's: one named beside gpu="cpu" is refused."""
    if driver is not None and (card or "").strip().lower() == BENCHMARK_CPU:
        raise ValueError('driver= names a GPU driver: a gpu="cpu" machine has none')
