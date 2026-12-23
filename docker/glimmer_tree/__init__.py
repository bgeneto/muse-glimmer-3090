# SPDX-License-Identifier: Apache-2.0
"""glimmer_q4: exact serving of Meta's fractional_q4 checkpoints in vLLM.

Loaded by vLLM's general-plugin hook (entry point in
glimmer_q4-0.1.dist-info/entry_points.txt) in every vLLM process.
"""

import logging
import os

_done = False


def register() -> None:
    global _done
    if _done:
        return
    from . import quant  # noqa: F401  (registers "glimmer_q4" + custom op)

    if os.environ.get("GLIMMER_Q4_TREE") == "1":
        # Lazy: tree.py only registers import hooks; vLLM's worker modules are
        # patched when (and if) they get imported in this process.
        try:
            from . import tree

            tree.install()
        except Exception as e:  # never break serving over an optional speedup
            logging.getLogger("vllm.glimmer_q4").warning("tree verification off: %r", e)

    if os.environ.get("GLIMMER_Q4_VISION_OFFLOAD") == "1":
        # Lazy as well: hooks GPUModelRunner.load_model when it gets imported.
        try:
            from . import vision_offload

            vision_offload.install()
        except Exception as e:
            logging.getLogger("vllm.glimmer_q4").warning("vision offload off: %r", e)

    _done = True
