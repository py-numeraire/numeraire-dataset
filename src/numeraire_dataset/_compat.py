"""Small compatibility shims for optional differences across ``numeraire`` versions."""

from __future__ import annotations

import inspect
from typing import Any


def return_type_kwargs(constructor: Any, return_type: str) -> dict[str, Any]:
    """Return the ``return_type`` keyword to forward to a numeraire view constructor.

    ``numeraire >= 0.3`` view constructors accept ``return_type="simple" | "log"`` so a caller can
    declare the algebra of the returns it is passing. Older ``0.2.x`` constructors have no such
    parameter and understand only simple-return algebra.

    The default ``"simple"`` is never forwarded, so both versions build an identical view. Any other
    value is forwarded only when the installed constructor actually accepts it; otherwise a clear
    version error is raised rather than silently ignoring the declaration (which would recreate the
    mixed-algebra bug these factories exist to avoid).
    """
    if return_type == "simple":
        return {}
    if "return_type" not in inspect.signature(constructor).parameters:
        raise ValueError(
            f"return_type={return_type!r} requires numeraire >= 0.3; the installed numeraire view "
            "constructor accepts only simple-return inputs. Upgrade numeraire or pass simple "
            "returns."
        )
    return {"return_type": return_type}
