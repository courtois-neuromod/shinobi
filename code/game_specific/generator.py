"""Event generator for Shinobi III: Return of the Ninja Master (``shinobi``).

Shinobi is the weakest of the four datasets and this module is deliberately conservative
about it. There is **no public RAM map** for Shinobi III (searched romhacking.net, TCRF
and SMW Central), and the integration's ``data.json`` was built by hand: roughly half its
entries are background/palette scratch (``backTree``, ``backbrush``, ...) with no
gameplay meaning.

What that costs, explicitly:

* ``EnemyDefeated`` is read from the steps of the score and is **untyped**; see
  :data:`KILL_SCORE_VALUES`.
* There are no ``Enemy_appeared`` / ``Enemy_disappeared`` / ``Enemy_counter`` events,
  because nothing in the current RAM map locates enemy objects.
* ``PlayerDied`` distinguishes only ``Enemy`` and ``Fall``, the two death states of the
  player's animation byte; see :data:`DEATH_CAUSES`.
* The end of the ninjutsu shield is not a recorded variable; see :func:`_ninjutsu`.

The events read from a counter (``lives``, ``health``, ``shurikens``, ``instantScore``) are
written on frames of play only: the game also moves these counters on the frame a life is
lost and during the bonus tally of a finished level.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from videogames_utils.events import screens
from videogames_utils.events.emit import EventAccumulator
from videogames_utils.events.spans import clip, constant_runs, nonzero_runs

TASK = "shinobi"

#: The rate the game was displayed at during acquisition: the task paced the emulator on
#: the screen's 60 Hz refresh, not at its native 59.9227 Hz. The play time the task logged
#: for each repetition and the gaps between repetition onsets both give 60.01 Hz.
FRAME_RATE = 60.0

#: Steps of ``instantScore`` for a defeated enemy, read on the recorded picture for each
#: value and counted over the 658 repetitions:
#:   200   basic enemies (all levels)                      12,039
#:   250   red ninja (level 1, first section)                 542
#:   300   mortars, machine guns (level 5); level 4       6,417
#:   350   basket-heads (level 1, first section)              823
#:   500   anti-riot cop (level 5), hovering ninja (level 4)  1,207
#:   700   armoured samurai (level 1)                       1,078
#:   1000  the samurai that closes the first section of level 1   274
#:   3000  the mini-boss that closes level 5                  158
#:   5000  the boss of level 1                                260
#: No step of 400 occurs.
KILL_SCORE_VALUES = frozenset({200, 250, 300, 350, 500, 700, 1000, 3000, 5000})

#: The smallest kill. The steps below it are not kills: 10 to 60 for an item picked up,
#: 120 for a crate broken, 60, 100 and 180 for a heart taken at full health, 100 for a steam
#: vent of level 4, and sums of those on one frame (40 to 190).
SMALLEST_KILL = min(KILL_SCORE_VALUES)

#: The enemies whose defeat ends a level or its first section (the steps of 1000 or more),
#: and how long before the closing fade their step can be: 152-153 frames for the boss of
#: level 1, 242 for the mini-boss of level 5, 160 for the samurai of level 1 in the five
#: repetitions recorded up to the end of the first section.
BOSS_SCORE = 1000
BOSS_TO_FADE_FRAMES = 300

#: The score of a boss is added at the end of its death sequence, not on the last hit. The
#: (misnamed) ``ride`` variable goes from 0 to 600 when the sequence starts: 127 frames
#: before the step of 5000 in level 1 (260 of 260), 65-73 frames before the step of 3000 in
#: level 5 (158 of 158).
#: The samurai of 1000 has no such sequence: its step is on the hit.
BOSS_DEATH_VALUE = 600
BOSS_DEATH_FRAMES = 150

#: Frames from the last hit on a boss to the start of its death sequence, by the score of
#: the boss. The boss of level 1 is drawn white for 19 frames from the hit and stands for
#: 21 more before the sequence starts: the white is on frames -40 to -22 of the picture in
#: 260 of 260 recordings, one frame after the hit that causes it. The mini-boss of level 5
#: has no fixed delay (the hit is 0 to 7 frames before the sequence): its event stays on
#: the start of the sequence.
BOSS_LAST_HIT_FRAMES = {5000: 41}

#: Drop of ``shurikens`` for the fan of eight thrown in a double jump.
SPREAD_SHURIKENS = 8
#: Shurikens a pick-up gives. A rise of one less is a pick-up and a throw on the same
#: frame (B pressed on that frame, the item's 10 points added): 14 rises of 4 in the dataset.
SHURIKEN_PICKUPS = (5, 20, 25)

#: ``status`` during the ninjutsu cast: 217 frames from the frame of the A press, with
#: ``blackScreen`` at 20 although the level stays on screen.
CAST_STATUS = 64

#: The lightning shield the cast leaves: it absorbs four hits. An absorbed hit reloads
#: ``hit_timer`` from 0 to 64 without a drop of ``health``.
SHIELD_HITS = 4
ABSORBED_HIT_TIMER = 64

#: Values of the (misnamed) ``blackScreen`` variable at $FF0024. It is a screen-mode
#: byte, non-zero whenever the game rather than the player drives the screen. Read off
#: rendered frames and every replay of the dataset:
#:
#:   40  scroll lock while an enemy wave attacks -- ordinary gameplay, the screen is NOT
#:       black; 105-231 frames, ~3 per level at fixed positions
#:   22 / 62 then 20  a section transition: fade out then fade in, 78-85 frames in all
#:   20  from the frame health reaches 0: the death sequence (56-439 frames), followed by
#:       21 on the frame the life is lost. A repetition is one life, so the recording stops
#:       there or one frame later: the fade back in at the checkpoint and the GAME OVER
#:       screen are never recorded. That last frame has ``lives`` negative in 6 repetitions
#:       (the last life), which is their ``Screen/GameOver`` row.
#:   20  with ``status`` 64: the ninjutsu cast, which is play (see :data:`CAST_STATUS`)
#:   22 / 62 running to the end of the recording: the level was completed -- the fade
#:       into the ROUND CLEAR bonus tally (level 1, 192 to 510 frames of it recorded) or the
#:       15-17 frames of fade before the recording stops (levels 4 and 5, and the five
#:       level-1 repetitions recorded up to the end of the first section)
SCREEN_SCROLL_LOCK = 40
SCREEN_LIFE_LOST = 21
SCREEN_LEVEL_END_VALUES = (22, 62)

#: Values the player's animation state (``status``, $FF415A) takes for the death
#: sequence, and the cause each one means. ``status`` switches to one of them on the very
#: frame ``health`` reaches 0 and holds it until the life is lost, and it takes neither
#: value at any other time. Over every death of the dataset, confirmed on the rendered
#: frames:
#:
#:   41  health drained by enemy hits: the player collapses in the play area (97-208 px
#:       from the top of the screen), 1 or 2 health left before the last hit.
#:   43  fell into a pit or into water: the player is about 150 px below the picture
#:       (369-381 px from its top) and the health bar is wiped in one frame, usually from full.
#:
#: No other death occurs in levels 1, 4 and 5, and the game has no level timer.
DEATH_CAUSES = {41: "Enemy", 43: "Fall"}

#: Genesis controller mapping for Shinobi III. B attacks, C jumps, A casts ninjutsu --
#: the same assignment the shipped generator uses.
BUTTON_ACTIONS = {
    "LEFT": "Action/Left", "RIGHT": "Action/Right", "UP": "Action/Up",
    "DOWN": "Action/Down", "B": "Action/Attack", "C": "Action/Jump",
    "A": "Action/Ninjutsu", "START": "Action/Start", "MODE": "Action/Select",
}


def shuriken_change(delta: int) -> Tuple[int, int]:
    """(picked up, thrown) for a change of ``delta`` of the ``shurikens`` counter on one frame."""
    if delta <= 0:
        return 0, -delta
    if delta + 1 in SHURIKEN_PICKUPS:
        return delta + 1, 1
    return delta, 0


def _transitions(series, predicate) -> List[int]:
    out, prev = [], False
    for frame, value in enumerate(series):
        now = bool(predicate(value))
        if now and not prev:
            out.append(frame)
        prev = now
    return out


def _col(repvars: dict):
    """``col(name)``: a variable of the repetition, zeros if it was not recorded."""
    n = len(repvars["health"])
    return lambda name: repvars.get(name, [0] * n)


def generate(repvars: dict, outcome: Optional[str] = None,
             stim_file: Optional[str] = None, **defaults):
    """Build the events DataFrame for one Shinobi repetition."""
    fs = FRAME_RATE
    n = len(repvars["health"])
    acc = EventAccumulator(fs, **defaults)
    col = _col(repvars)

    _actions(acc, repvars)
    acc.add("LevelStarted", 0)
    deaths = _deaths(col, n)
    labels = _screen_labels(col, n, deaths)
    play = [label == screens.GAMEPLAY for label in labels]
    _player_events(acc, col, n, deaths, play)
    screens.emit(acc, labels)
    completed = level_completed(col, labels, play)
    if completed is not None:
        acc.add("LevelCompleted", completed)
    # Shinobi's single form: one row per stretch of frames on which the player is alive.
    for start, stop, _ in constant_runs([0] * n, keep=screens.alive_mask(labels)):
        acc.add("PlayerState/Normal", start, stop)
    _ninjutsu(acc, col, n, labels)
    _combat_events(acc, col, n, play)
    return acc.to_frame()


def play_frames(repvars: dict) -> List[bool]:
    """True on the frames of ``Screen/Gameplay``."""
    n = len(repvars["health"])
    col = _col(repvars)
    labels = _screen_labels(col, n, _deaths(col, n))
    return [label == screens.GAMEPLAY for label in labels]


def kills(step: int) -> int:
    """How many enemies a step of the score is.

    A value of :data:`KILL_SCORE_VALUES` is one. A larger step outside the table is two
    score events on one frame: two kills when it is the sum of two kill values (600, two
    flying enemies of 300 hit by one dive kick: 4 in the dataset), otherwise a kill with the
    points of a crate or an item (210 to 320: 25).
    """
    if step in KILL_SCORE_VALUES:
        return 1
    if step < SMALLEST_KILL:
        return 0
    return 2 if any(step - value in KILL_SCORE_VALUES for value in KILL_SCORE_VALUES) else 1


def level_completed(col, labels: List[str], play: List[bool]) -> Optional[int]:
    """The frame of ``LevelCompleted``, or None when the level was not finished.

    A finished level ends the recording on its closing fade (``Screen/LevelEnd``). The
    event is the player's last action: the last hit on the enemy that closes the level
    (see :data:`BOSS_SCORE` and :func:`defeat_frame`). Level 4 has no such enemy: the event
    is the start of the fade, when the player leaves the section.
    """
    runs = constant_runs(labels)
    if not runs or runs[-1][2] != screens.LEVEL_END:
        return None
    fade = runs[-1][0]
    score = col("instantScore")
    for frame in range(fade - 1, max(fade - BOSS_TO_FADE_FRAMES, 0), -1):
        if play[frame] and score[frame] - score[frame - 1] >= BOSS_SCORE:
            return defeat_frame(col, frame)
    return fade


def defeat_frame(col, step: int) -> int:
    """The frame an enemy is defeated, from the frame ``step`` of its score.

    The frame of the step, except for a boss, whose score comes at the end of its death
    sequence: the last hit, a fixed number of frames before the sequence starts (see
    :data:`BOSS_DEATH_VALUE` and :data:`BOSS_LAST_HIT_FRAMES`).
    """
    score, sequence = col("instantScore"), col("ride")
    value = score[step] - score[step - 1]
    if value < BOSS_SCORE:
        return step
    for frame in range(step, max(step - BOSS_DEATH_FRAMES, 0), -1):
        if sequence[frame] == BOSS_DEATH_VALUE and sequence[frame - 1] == 0:
            return max(frame - BOSS_LAST_HIT_FRAMES.get(value, 0), 0)
    return step


def _actions(acc: EventAccumulator, repvars: dict) -> None:
    for button, trial_type in BUTTON_ACTIONS.items():
        series = repvars.get(button)
        if not series:
            continue
        held, start = False, 0
        for frame, value in enumerate(series):
            if value and not held:
                held, start = True, frame
            elif not value and held:
                acc.add(trial_type, start, frame - 1, button=button)
                held = False
        if held:
            acc.add(trial_type, start, len(series) - 1, button=button)


def _deaths(col, n: int) -> List[Tuple[int, int, str]]:
    """``(onset, stop, cause)`` for each death; see :data:`DEATH_CAUSES`.

    ``onset`` is the frame ``status`` enters a death state, which is the frame health
    reaches 0. ``stop`` is the frame the life is lost -- ``lives`` only drops once the
    death animation and fade have played, 56 to 439 frames later -- or the last frame when the
    recording stops before that (this happens with falls), which a death keyed
    on ``lives`` alone would miss.
    """
    status = col("status")
    lives = col("lives")
    out = []
    for onset in _transitions(status, lambda v: v in DEATH_CAUSES):
        stop = next((f for f in range(onset + 1, n) if lives[f] < lives[f - 1]), n - 1)
        out.append((onset, stop, DEATH_CAUSES[status[onset]]))
    return out


def _screen_labels(col, n: int, deaths: List[Tuple[int, int, str]]) -> List[str]:
    """One screen label per frame; see :mod:`..screens` and :data:`SCREEN_SCROLL_LOCK`.

    Every non-zero stretch of ``blackScreen`` other than the scroll lock and the ninjutsu
    cast is a stretch the player does not control, Transition by default. Inside it: from
    the frame health reached zero to the frame the life is lost (or the recording stops)
    is the death sequence; a last frame on which ``lives`` is negative (the last life was
    lost) is ``Screen/GameOver``; and a fade of value 22 or 62 that runs to the end of the
    recording is the end of a completed level.
    """
    mode = col("blackScreen")
    lives = col("lives")
    status = col("status")
    labels = [screens.GAMEPLAY] * n
    for start, stop, value in constant_runs(
            [bool(v) and v != SCREEN_SCROLL_LOCK and status[f] != CAST_STATUS
             for f, v in enumerate(mode)]):
        if value:
            screens.fill(labels, start, stop, screens.TRANSITION)

    for onset, stop, _ in deaths:
        # The black screen of the life loss (21) is the end of the death sequence. A
        # recording runs one frame past the life loss in 92 of the 115 deaths.
        while stop + 1 < n and mode[stop + 1] == SCREEN_LIFE_LOST and lives[stop + 1] >= 0:
            stop += 1
        screens.fill(labels, onset, stop, screens.DEATH)
    for frame in range(n):
        if lives[frame] < 0 and labels[frame] == screens.TRANSITION:
            labels[frame] = screens.GAME_OVER

    runs = constant_runs(labels)
    if runs and runs[-1][2] == screens.TRANSITION and mode[runs[-1][0]] in SCREEN_LEVEL_END_VALUES:
        screens.fill(labels, runs[-1][0], runs[-1][1], screens.LEVEL_END)
    return labels


def _player_events(acc: EventAccumulator, col, n: int,
                   deaths: List[Tuple[int, int, str]], play: List[bool]) -> None:
    """PlayerDamaged, HealthGained, PlayerDied/*, LifeGained, PlayerState/HitRecovery.

    The counters are read on frames of play. On the frame a life is lost the game refills
    ``health``, and it awards lives during the bonus tally of a finished level: neither is
    an event of the play.
    """
    health = col("health")
    lives = col("lives")

    damaged = []
    for frame in range(1, n):
        if not play[frame]:
            continue
        delta = health[frame] - health[frame - 1]
        if delta < 0:
            # The drop to 0 that starts a death is on a Screen/Death frame, which is not
            # play: it is the death, not a hit.
            acc.add("PlayerDamaged", frame)
            damaged.append(frame)
        elif delta > 0:
            acc.add("HealthGained", frame)

    # Post-hit recovery. `hit_timer` (added in this release, see ram.SHINOBI_CANDIDATES)
    # is set to 80 or 64 on the frame health drops and counts down once per frame while
    # the player flashes. The same byte also runs from 48 after knock-backs that cost no
    # health and idles at 1 for ~25 frames at other moments, so only stretches that begin
    # on a PlayerDamaged are used. A stretch is cut where health reaches 0, since the
    # counter keeps running through the death animation.
    # A ninjutsu cast freezes the counter at 1 and reloads it afterwards: the recovery
    # ends where the cast starts (the player stops blinking there).
    hit_timer, status = col("hit_timer"), col("status")
    for start, stop, _ in nonzero_runs(hit_timer, split_on_value_change=False):
        if not any(abs(start - f) <= 3 for f in damaged):
            continue
        cuts = [f for f in range(start, stop + 1) if health[f] == 0 or status[f] == CAST_STATUS]
        acc.add("PlayerState/HitRecovery", start, clip(start, stop, cuts[:1]))

    # The shipped pipeline has no player-death event at all. The cause comes from the
    # death state `status` enters (see DEATH_CAUSES). As in the Mario games, an enemy
    # death is a point event (the sequence that follows is the Screen/Death row) and a
    # fall runs from the frame the death state starts to the life loss.
    for onset, stop, cause in deaths:
        acc.add(f"PlayerDied/{cause}", onset, stop if cause == "Fall" else None)

    for frame in range(1, n):
        if play[frame] and lives[frame] > lives[frame - 1]:
            acc.add("LifeGained", frame)


def _ninjutsu(acc: EventAccumulator, col, n: int, labels: List[str]) -> None:
    """``PlayerState/Ninjutsu``: from the press that starts the cast to the end of the
    lightning shield it leaves.

    The cast starts on the frame of the A press (``status`` 64 for 217 frames). The shield
    is drawn around the player one frame in four; its end is not a recorded variable. It
    is taken as the first of: the fourth hit absorbed (see :data:`SHIELD_HITS`), the frame
    before the first drop of ``health`` (a death, or a hit the shield no longer took), the
    last frame before a ``Screen/Transition`` or the ``Screen/LevelEnd`` (the shield does
    not pass to the next section and is not drawn during the end of the level: in the one
    cast followed by a section change it is drawn up to the first frame of the fade and
    never after, and in the six that reach the end of the level it is last drawn within 3
    frames of the start of the closing fade), or the end of the recording.
    """
    status, timer, health = col("status"), col("hit_timer"), col("health")
    starts = _transitions(status, lambda v: v == CAST_STATUS)
    for index, start in enumerate(starts):
        limit = starts[index + 1] - 1 if index + 1 < len(starts) else n - 1
        cast_end = start
        while cast_end < limit and status[cast_end + 1] == CAST_STATUS:
            cast_end += 1
        stop, absorbed = limit, 0
        # The frame after the cast reloads the timer for the invulnerability that follows.
        for frame in range(cast_end + 2, limit + 1):
            if health[frame] < health[frame - 1] or labels[frame] in (screens.TRANSITION,
                                                                      screens.LEVEL_END):
                stop = frame - 1
                break
            if timer[frame - 1] == 0 and timer[frame] == ABSORBED_HIT_TIMER:
                absorbed += 1
                if absorbed == SHIELD_HITS:
                    stop = frame
                    break
        acc.add("PlayerState/Ninjutsu", start, stop)


def _combat_events(acc: EventAccumulator, col, n: int, play: List[bool]) -> None:
    """EnemyDefeated, ProjectileAppeared/*, ItemCollected/*, on frames of play.

    Outside play the same counters move without an event: the bonus tally of a finished
    level adds to the score in steps of 500 and 1000, and the frame a life is lost resets
    ``shurikens``.
    """
    score = col("instantScore")
    shurikens = col("shurikens")
    ninjutsu = col("ninjitsu")
    for frame in range(1, n):
        if not play[frame]:
            continue
        for _ in range(kills(score[frame] - score[frame - 1])):
            acc.add("EnemyDefeated", defeat_frame(col, frame))
        picked, thrown = shuriken_change(shurikens[frame] - shurikens[frame - 1])
        if thrown == SPREAD_SHURIKENS:
            acc.add("ProjectileAppeared/ShurikenSpread", frame)
        elif thrown:
            # A drop of 2 or 3 (4 in the dataset) is written as one throw.
            acc.add("ProjectileAppeared/Shuriken", frame)
        if picked:
            # The amount picked up is not carried on the row; it is recoverable from
            # `shurikens` in the repetition's _variables.json.
            acc.add("ItemCollected/Shurikens", frame)
        # The ninjutsu item: one more cast on the counter (2 in the dataset).
        if ninjutsu[frame] > ninjutsu[frame - 1]:
            acc.add("ItemCollected/Ninjutsu", frame)
