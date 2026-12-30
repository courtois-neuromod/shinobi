"""RAM invariants specific to Shinobi III, run on every repetition after the shared ones.

Like the shared checks, each one recomputes its quantity straight from
``_variables.json`` rather than calling the generator.
"""

from __future__ import annotations

import collections

from .generator import (CAST_STATUS, DEATH_CAUSES, KILL_SCORE_VALUES, SCREEN_SCROLL_LOCK,
                        SMALLEST_KILL, SPREAD_SHURIKENS)

#: ``blackScreen`` during play: 0, and the scroll lock of an enemy wave.
PLAY_MODES = (0, SCREEN_SCROLL_LOCK)


def _diff_decreases(series) -> int:
    return sum(1 for i in range(1, len(series)) if series[i] < series[i - 1])


def check_repetition(events, repvars, summary, path, report) -> None:
    """Deaths against the death states and the lives counter, post-hit recovery against
    the hits, and the counter events against the counters on the frames of play."""
    tt = events["trial_type"].astype(str)
    counts = collections.Counter(tt)
    deaths = sum(n for t, n in counts.items()
                 if t == "PlayerDied" or t.startswith("PlayerDied/"))
    if "status" in repvars:
        # Every life loss is preceded by a death state; a death state may have no life
        # loss when the recording stops during the death animation.
        status = repvars["status"]
        expected = sum(1 for i, v in enumerate(status)
                       if v in DEATH_CAUSES and (i == 0 or status[i - 1] != v))
        if expected != deaths:
            report.add("V1", "death count disagrees with the status death states", path,
                       f"status says {expected}, events say {deaths}")
        if "lives" in repvars and _diff_decreases(repvars["lives"]) > deaths:
            report.add("V1", "more lives lost than deaths", path,
                       f"lives drops {_diff_decreases(repvars['lives'])} times, "
                       f"{deaths} PlayerDied events")

    recovery = events[tt == "PlayerState/HitRecovery"]
    hits = events[tt == "PlayerDamaged"]["frame_start"].astype(int).tolist()
    if len(recovery) > len(hits):
        report.add("V1", "more HitRecovery rows than PlayerDamaged", path,
                   f"{len(recovery)} recoveries, {len(hits)} hits")
    stray = sum(1 for f in recovery["frame_start"].astype(int)
                if not any(abs(f - h) <= 3 for h in hits))
    if stray:
        report.add("V1", "HitRecovery not anchored on a PlayerDamaged", path,
                   f"{stray} row(s) start more than 3 frames from any hit")

    if all(name in repvars
           for name in ("blackScreen", "status", "instantScore", "shurikens", "lives")):
        _check_counters(events, tt, counts, repvars, path, report)


def _check_counters(events, tt, counts, repvars, path, report) -> None:
    """Kills, spreads, casts and lives gained recounted from the variables, and no counter
    event outside play."""
    mode, status = repvars["blackScreen"], repvars["status"]
    score, shurikens, lives = repvars["instantScore"], repvars["shurikens"], repvars["lives"]
    n = len(mode)
    play = [mode[f] in PLAY_MODES or status[f] == CAST_STATUS for f in range(n)]

    steps = [score[f] - score[f - 1] for f in range(1, n) if play[f]]
    # At least one kill per step of a kill value or more; a step outside the table is one or two.
    low = sum(1 for step in steps if step >= SMALLEST_KILL)
    high = low + sum(1 for step in steps
                     if step >= SMALLEST_KILL and step not in KILL_SCORE_VALUES)
    if not low <= counts.get("EnemyDefeated", 0) <= high:
        report.add("V1", "EnemyDefeated count disagrees with the score steps", path,
                   f"{low} to {high} kills in the score, {counts.get('EnemyDefeated', 0)} rows")

    spreads = sum(1 for f in range(1, n)
                  if play[f] and shurikens[f - 1] - shurikens[f] == SPREAD_SHURIKENS)
    if spreads != counts.get("ProjectileAppeared/ShurikenSpread", 0):
        report.add("V1", "ShurikenSpread count disagrees with the drops of 8", path,
                   f"{spreads} drops, {counts.get('ProjectileAppeared/ShurikenSpread', 0)} rows")

    casts = [f for f in range(1, n) if status[f] == CAST_STATUS and status[f - 1] != CAST_STATUS]
    rows = sorted(events[tt == "PlayerState/Ninjutsu"]["frame_start"].astype(int))
    if casts != rows:
        report.add("V1", "PlayerState/Ninjutsu rows do not start on the casts", path,
                   f"casts at {casts}, rows at {rows}")

    gained = sum(1 for f in range(1, n) if play[f] and lives[f] > lives[f - 1])
    if gained != counts.get("LifeGained", 0):
        report.add("V1", "LifeGained disagrees with the lives counter during play", path,
                   f"counter says {gained}, events say {counts.get('LifeGained', 0)}")

    counter = (tt.isin(("EnemyDefeated", "HealthGained", "LifeGained", "PlayerDamaged",
                        "ItemCollected/Shurikens", "ItemCollected/Ninjutsu"))
               | tt.str.startswith("ProjectileAppeared/"))
    outside = sum(1 for f in events[counter]["frame_start"].astype(int)
                  if not play[f] or lives[f] < lives[f - 1])
    if outside:
        report.add("V1", "counter event outside play", path,
                   f"{outside} row(s) on a frame that is not play or on a life loss")
