"""How a repetition ended.

The labels, shared by the CNeuroMod videogame datasets:

    cleared      the player left the level alive: by its end, or by a warp
    failed       the repetition ended on the loss of a life
    interrupted  the recording stops in the middle of play

The label says how the repetition ended, not why. The cause of a failure is the
``PlayerDied/*`` event of the repetition.

**shinobi.** A repetition is one life. The shipped logic asked "did the player lose a
life" from the ``lives`` counter, and missed the deaths whose recording stopped before
it dropped. The player's animation state (``status``, $FF415A) enters a dedicated value
on the frame of every death, 41 for health drained by enemies and 43 for a fall, and
that is what is tested now. A recording that stopped in the middle of play would read
``cleared``; the dataset has none (every ``cleared`` repetition has a ``LevelCompleted``
event, which the validation checks). ``unknown`` is returned when ``status`` was not
recorded.
"""

from __future__ import annotations

from .generator import DEATH_CAUSES


def shinobi_outcome(repvars: dict) -> str:
    """Outcome for Shinobi III.

    ``failed`` if ``status`` entered a death state (see
    :data:`.generator.DEATH_CAUSES`), ``cleared`` if it never did. As before,
    ``cleared`` is a statement about survival, not about reaching the end of the stage.
    """
    try:
        status = repvars["status"]
        if any(value in DEATH_CAUSES for value in status):
            return "failed"
        return "cleared"
    except (KeyError, IndexError, TypeError):
        return "unknown"


outcome = shinobi_outcome
