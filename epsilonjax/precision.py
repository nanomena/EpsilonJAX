# Added 2026-11-16 by EpsilonJAX contributors. GPL-3.0-only.
"""Local fp64 contexts for the few places Java explicitly uses double."""

import jax

if hasattr(jax, "enable_x64"):
    enable_x64 = jax.enable_x64
else:
    from jax.experimental import enable_x64
