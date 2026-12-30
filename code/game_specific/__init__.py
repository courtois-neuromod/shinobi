"""What :mod:`videogames_utils.events` needs to know about
Shinobi III: Return of the Ninja Master (Genesis).

See :class:`videogames_utils.events.game.Game`.
"""

from videogames_utils.events.game import Game

from . import docs, generator, outcome, ram, replays, validation
from .vocabulary import VOCABULARY


GAME = Game(
    task="shinobi",
    name="Shinobi III: Return of the Ninja Master (Genesis)",
    game_id="ShinobiIIIReturnOfTheNinjaMaster-Genesis",
    frame_rate=generator.FRAME_RATE,
    vocabulary=VOCABULARY,
    buttons=generator.BUTTON_ACTIONS,
    generate=generator.generate,
    outcome=outcome.outcome,
    summary=replays.summary,
    scenario=replays.scenario,
    process_variables=replays.process_variables,
    form_states=frozenset({"PlayerState/Normal"}),
    form_var=None,
    state_timers=(),
    coin_var=None,
    # A life awarded by the bonus tally of a finished level is not a LifeGained: the
    # game's own check counts the rises of `lives` during play.
    lives_var=None,
    # The player keeps control between the last hit on a boss and the closing fade.
    completion_lead=(generator.BOSS_TO_FADE_FRAMES + generator.BOSS_DEATH_FRAMES
                     + max(generator.BOSS_LAST_HIT_FRAMES.values())),
    check_repetition=validation.check_repetition,
    # A level is completed when the recording ends on the end-of-level fade. Every cleared
    # repetition of the dataset does; a recording that stopped short of it would be a warning.
    completion_miss=("warning", "recording stopped before the end-of-level fade"),
    reference=docs.REFERENCE,
    not_emitted=docs.NOT_EMITTED,
    golden_sessions=[("sub-01", "ses-002")],
    ram_candidates=ram.SHINOBI_CANDIDATES,
    # The task logged each repetition's duration in the events.tsv, also for the plays
    # whose .bk2 was lost; it is kept as logged_duration next to the .bk2 duration.
    logged_duration=True,
)
