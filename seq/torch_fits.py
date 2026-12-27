

"""
Whether the torch installed here has kernels for this machine's GPU, known before a dataset or a policy's weights are
read: a build that has none installs, imports and loads, and fails at the first number it works out on the GPU, "no
kernel image is available for execution on the device".

    refused = unfit()       # MissingPackage: which GPU, the CUDA this torch was built for, what to install; or None

In one sentence: the CUDA that torch says it was built for in its own version.py -> each GPU's name and compute
capability, as nvidia-smi has them -> the table that `sequence deploy` refuses a build by.

WHY never by torch: asking it sets CUDA up in this process, before the policy's own code has said which GPU it takes or
how much of its memory; and a policy that is no torch's never imports it.
"""
from __future__ import annotations

import importlib.util
import os
import re
import runpy
from pathlib import Path

from sequence_ai.errors import MissingPackage


def unfit() -> MissingPackage | None:
    """Why no GPU of this machine runs the torch installed here. None where one does, where the GPUs are hidden from it
    or none is here, and where torch is not installed, is a build without CUDA or is none of PyTorch's own wheels."""
    torch = importlib.util.find_spec("torch")
    if torch is None or not torch.origin or os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        return None
    file = Path(torch.origin).with_name("version.py")
    its = runpy.run_path(str(file)) if file.is_file() else {}
    from sequence_ai.base.constants.torch_builds import CARD_OLDEST, cuda_number
    from sequence_ai.doctor import nvidia_smi, torch_refusal

    if not its.get("cuda") or cuda_number(its["cuda"]) >= max(CARD_OLDEST.values()):
        return None
    said = nvidia_smi("name,compute_cap") or []
    gpus = re.findall(r"^(.+), (\d+\.\d+)$", "\n".join(said), re.M)
    refused = torch_refusal(its["__version__"], its["cuda"], gpus) if len(gpus) == len(said) else None
    return MissingPackage(refused[0], hint=refused[1]) if refused else None
