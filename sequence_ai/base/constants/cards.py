"""The cards a policy's worker runs on, POLICY_GPUS, by the names the platform gives them - the help of a deploy's
--gpu says them, and the platform's price list is held to them - and a GPU driver's major version, DRIVER."""
import re









POLICY_GPUS = ("A100", "A100-40GB", "H100", "L4", "RTX-PRO-6000")


DRIVER = r"^[1-9][0-9]{2}$"


def driver_major(version: str | None) -> str | None:
    """The major version of a driver as nvidia-smi says it ("580.178.04" -> "580"); None for anything that is not one."""
    head = (version or "").strip().split(".", 1)[0]
    return head if re.fullmatch(DRIVER, head) else None
