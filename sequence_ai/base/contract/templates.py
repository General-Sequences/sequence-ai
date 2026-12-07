"""
Official template weights — `template://<name>[@v<n>]`, the one weights reference that is not the deployer's own.

In one sentence: a template's code (or `seq.Weights.template("pi05-droid")`) names the official checkpoint by template
name → the gateway resolves the name, and the version when none is pinned, against the platform's public template
store at submit and pins it into the deployment version → the build copies that one version into the deployment's
own volume, so neither the code nor the deployer ever names a bucket or a provider.

"""
from __future__ import annotations

import re

TEMPLATE_SCHEME = "template://"

_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
_VERSION = re.compile(r"v([1-9][0-9]{0,8})")


def parse_template(uri: str) -> tuple[str, int | None]:
    """`template://<name>[@v<n>]` → (name, n or None). Raises ValueError naming the problem."""
    if not uri.startswith(TEMPLATE_SCHEME):
        raise ValueError(f"{uri!r} is not a template:// reference")
    name, _, ver = uri[len(TEMPLATE_SCHEME):].strip().rstrip("/").partition("@")
    if not _NAME.fullmatch(name):
        raise ValueError(f"{uri!r}: a template name is 1-64 lowercase letters, digits or '-', starting with a "
                         "letter or digit, e.g. template://pi05-droid")
    if not ver:
        return name, None
    m = _VERSION.fullmatch(ver)
    if not m:
        raise ValueError(f"{uri!r}: pin a version as template://{name}@v<n>, e.g. @v1")
    return name, int(m.group(1))
