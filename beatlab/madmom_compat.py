"""Compatibility adjustment for madmom's ragged DBN candidate scores."""

from __future__ import annotations

import inspect
import textwrap


def patch_ragged_dbn_candidate_selection() -> None:
    """Keep first-maximum selection without coercing ragged DBN paths to an array."""
    import madmom.features.downbeats as downbeats

    processor = downbeats.DBNDownBeatTrackingProcessor
    if getattr(processor, "_beatlab_ragged_patch", False):
        return
    source = inspect.getsource(processor.process)
    old = "best = np.argmax(np.asarray(results)[:, 1])"
    new = "best = max(range(len(results)), key=lambda index: results[index][1])"
    if new in source:
        return
    if old not in source:
        raise RuntimeError("madmom DBN process implementation changed; update compatibility patch")
    namespace = vars(downbeats)
    exec(
        compile(
            textwrap.dedent(source).replace(old, new), inspect.getsourcefile(processor), "exec"
        ),
        namespace,
    )
    processor.process = namespace["process"]
    processor._beatlab_ragged_patch = True
