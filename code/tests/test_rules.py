"""Rule tests for the shinobi event generator, on synthetic variables.

Run from the dataset root:

    pytest code/tests/test_rules.py

Each test writes the variables of a short repetition by hand and checks the rows the generator
gives for them: one test per rule of ``code/game_specific/generator.py``. No file of the dataset
is read, so the tests run on a clone without the annex content.
"""

import os.path as op
import sys

from videogames_utils.events.game import load_game

sys.path.insert(0, op.dirname(__file__))
from synthetic import rows, series  # noqa: E402

DATAPATH = op.abspath(op.join(op.dirname(__file__), "..", ".."))
GAME = load_game(DATAPATH)


def blank(n, **variables):
    """A repetition of ``n`` frames of play at full health with nothing happening."""
    v = {"health": [16] * n, "lives": [2] * n, "shurikens": [50] * n, "instantScore": [0] * n}
    v.update(variables)
    return v


def test_blank_repetition():
    events = GAME.generate(blank(120))
    assert rows(events, "LevelStarted") == [("LevelStarted", 0, 0)]
    assert rows(events, "Screen") == [("Screen/Gameplay", 0, 119)]
    assert rows(events, "PlayerState") == [("PlayerState/Normal", 0, 119)]
    assert rows(events, "PlayerDied") == []


def steps(n, *at):
    """A counter of ``n`` frames that changes by ``delta`` on each ``(frame, delta)``."""
    out, value, moves = [], 0, dict(at)
    for frame in range(n):
        value += moves.get(frame, 0)
        out.append(value)
    return out


def frames(events, prefix):
    return [frame for _, frame, _ in rows(events, prefix)]


# ---------------------------------------------------------------- kills

def test_each_kill_value_of_the_score_is_one_defeat():
    values = (200, 250, 300, 350, 500, 700, 1000, 3000, 5000)
    score = steps(200, *((10 + 10 * i, v) for i, v in enumerate(values)))
    events = GAME.generate(blank(200, instantScore=score))
    assert frames(events, "EnemyDefeated") == [10 + 10 * i for i in range(len(values))]


def test_items_and_crates_are_not_defeats():
    score = steps(200, (10, 10), (20, 60), (30, 100), (40, 120), (50, 180), (60, 190), (70, 110))
    assert frames(GAME.generate(blank(200, instantScore=score)), "EnemyDefeated") == []


def test_a_kill_with_a_crate_on_the_same_frame_is_one_defeat():
    score = steps(100, (10, 210), (20, 320), (30, 260))
    assert frames(GAME.generate(blank(100, instantScore=score)), "EnemyDefeated") == [10, 20, 30]


def test_two_kills_on_one_frame_are_two_defeats():
    score = steps(100, (10, 600))
    assert frames(GAME.generate(blank(100, instantScore=score)), "EnemyDefeated") == [10, 10]


def test_the_bonus_tally_is_not_a_defeat():
    n = 300
    mode = series(n, 0, (200, n - 1, 22))
    score = steps(n, (100, 5000), (250, 1000), (260, 500))
    events = GAME.generate(blank(n, blackScreen=mode, instantScore=score))
    assert frames(events, "EnemyDefeated") == [100]


# ------------------------------------------------- counters outside play

def death(n, onset, lost, cause=41):
    """A death: ``status`` enters the death state with health at 0, and the life is lost on
    frame ``lost``, where the game refills health and resets the shurikens to 50."""
    return {"status": series(n, 0, (onset, n - 1, cause)),
            "health": series(n, 16, (onset - 60, onset - 1, 2), (onset, lost - 1, 0)),
            "blackScreen": series(n, 0, (onset, lost - 1, 20), (lost, n - 1, 21)),
            "lives": series(n, 2, (lost, n - 1, 1)),
            "shurikens": series(n, 30, (lost, n - 1, 50)), "instantScore": [0] * n}


def test_the_refill_on_the_life_loss_is_not_a_pickup():
    events = GAME.generate(death(400, 200, 398))
    assert rows(events, "HealthGained") == []
    assert rows(events, "ItemCollected") == []
    assert rows(events, "PlayerDied") == [("PlayerDied/Enemy", 200, 200)]


def test_the_frame_after_the_life_loss_ends_the_death_screen():
    events = GAME.generate(death(400, 200, 398))
    assert rows(events, "Screen") == [("Screen/Gameplay", 0, 199), ("Screen/Death", 200, 399)]
    assert rows(events, "PlayerState/Normal") == [("PlayerState/Normal", 0, 199)]


def test_the_frame_after_the_loss_of_the_last_life_is_game_over():
    v = death(400, 200, 398)
    v["lives"] = series(400, 0, (398, 399, -1))
    assert rows(GAME.generate(v), "Screen")[-2:] == [("Screen/Death", 200, 398), ("Screen/GameOver", 399, 399)]


def test_the_shuriken_reset_on_the_life_loss_is_not_a_throw():
    v = death(400, 200, 398)
    v["shurikens"] = series(400, 60, (398, 399, 50))
    assert rows(GAME.generate(v), "ProjectileAppeared") == []


def test_a_life_picked_up_during_play_is_gained():
    events = GAME.generate(blank(100, lives=series(100, 2, (40, 99, 3))))
    assert frames(events, "LifeGained") == [40]


def test_a_life_awarded_by_the_bonus_tally_is_not_gained():
    n = 300
    v = blank(n, blackScreen=series(n, 0, (200, n - 1, 22)), lives=series(n, 2, (250, n - 1, 3)))
    assert rows(GAME.generate(v), "LifeGained") == []


# ------------------------------------------------------------- shurikens

def test_a_throw_a_spread_and_a_pickup():
    shurikens = steps(100, (0, 50), (10, -1), (20, -8), (30, 5), (40, -2), (50, -3))
    events = GAME.generate(blank(100, shurikens=shurikens))
    assert rows(events, "ProjectileAppeared") == [
        ("ProjectileAppeared/Shuriken", 10, 10), ("ProjectileAppeared/ShurikenSpread", 20, 20),
        ("ProjectileAppeared/Shuriken", 40, 40), ("ProjectileAppeared/Shuriken", 50, 50)]
    assert frames(events, "ItemCollected") == [30]


def test_a_pickup_and_a_throw_on_one_frame_are_two_rows():
    v = blank(100, shurikens=steps(100, (0, 49), (30, 4), (60, 19), (80, 20)))
    events = GAME.generate(v)
    assert frames(events, "ProjectileAppeared/Shuriken") == [30, 60]
    assert frames(events, "ItemCollected/Shurikens") == [30, 60, 80]
    assert GAME.summary(v, events)["ShurikensThrown"] == 2


def test_a_ninjutsu_item_is_collected():
    events = GAME.generate(blank(100, ninjitsu=series(100, 1, (40, 99, 2))))
    assert rows(events, "ItemCollected") == [("ItemCollected/Ninjutsu", 40, 40)]


# ------------------------------------------------------- ninjutsu

CAST = 217


def cast(n, press, **variables):
    """A ninjutsu cast: ``status`` 64 and ``blackScreen`` 20 for 217 frames from the press, the
    counter dropping 2 frames after the cast, and the timer reloaded on the frame after it."""
    end = press + CAST - 1
    v = blank(n, status=series(n, 0, (press, end, 64)), blackScreen=series(n, 0, (press, end, 20)),
              ninjitsu=series(n, 1, (end + 3, n - 1, 0)), hit_timer=countdown(n, (end + 1, 64)))
    v.update(variables)
    return v


def countdown(n, *reloads):
    """``hit_timer``: set to ``value`` on each ``(frame, value)`` and counting down to 0."""
    out, value, at = [], 0, dict(reloads)
    for frame in range(n):
        value = at.get(frame, max(value - 1, 0))
        out.append(value)
    return out


def test_the_cast_is_play_and_the_row_starts_on_the_press():
    events = GAME.generate(cast(600, 100))
    assert rows(events, "Screen") == [("Screen/Gameplay", 0, 599)]
    assert rows(events, "PlayerState/Ninjutsu") == [("PlayerState/Ninjutsu", 100, 599)]
    assert rows(events, "PlayerState/Normal") == [("PlayerState/Normal", 0, 599)]
    assert rows(events, "WeaponPowerupStarted") == []


def test_the_shield_ends_on_the_fourth_hit_absorbed():
    n, end = 1200, 100 + CAST
    timer = countdown(n, (end, 64), (400, 64), (500, 64), (600, 64), (700, 64), (800, 64))
    events = GAME.generate(cast(n, 100, hit_timer=timer))
    assert rows(events, "PlayerState/Ninjutsu") == [("PlayerState/Ninjutsu", 100, 700)]
    assert rows(events, "PlayerDamaged") == []


def test_a_knock_back_is_not_a_hit_absorbed():
    n, end = 1200, 100 + CAST
    timer = countdown(n, (end, 64), (400, 48), (500, 48), (600, 48), (700, 48))
    events = GAME.generate(cast(n, 100, hit_timer=timer))
    assert rows(events, "PlayerState/Ninjutsu") == [("PlayerState/Ninjutsu", 100, n - 1)]


def test_the_shield_ends_before_a_hit_that_costs_health():
    n, end = 1200, 100 + CAST
    timer = countdown(n, (end, 64), (400, 64), (900, 64))
    events = GAME.generate(cast(n, 100, hit_timer=timer, health=series(n, 16, (900, n - 1, 14))))
    assert rows(events, "PlayerState/Ninjutsu") == [("PlayerState/Ninjutsu", 100, 899)]
    assert frames(events, "PlayerDamaged") == [900]


def test_the_shield_ends_with_the_death():
    n = 1200
    v = cast(n, 100)
    v.update(death(n, 800, 1100))
    v["status"] = [64 if 100 <= f < 100 + CAST else s for f, s in enumerate(v["status"])]
    v["blackScreen"] = [20 if 100 <= f < 100 + CAST else m for f, m in enumerate(v["blackScreen"])]
    v["health"] = series(n, 2, (800, 1099, 0), (1100, n - 1, 16))
    events = GAME.generate(v)
    assert rows(events, "PlayerState/Ninjutsu") == [("PlayerState/Ninjutsu", 100, 799)]


def test_the_shield_does_not_pass_to_the_next_section():
    n = 1500
    v = cast(n, 100)
    v["blackScreen"] = [22 if 700 <= f < 740 else 20 if 740 <= f < 780 else m
                        for f, m in enumerate(v["blackScreen"])]
    events = GAME.generate(v)
    assert rows(events, "Screen/Transition") == [("Screen/Transition", 700, 779)]
    assert rows(events, "PlayerState/Ninjutsu") == [("PlayerState/Ninjutsu", 100, 699)]


def test_the_shield_is_not_drawn_during_the_end_of_the_level():
    n = 1500
    v = cast(n, 100)
    v["blackScreen"] = [22 if f >= 1000 else m for f, m in enumerate(v["blackScreen"])]
    events = GAME.generate(v)
    assert rows(events, "Screen/LevelEnd") == [("Screen/LevelEnd", 1000, n - 1)]
    assert rows(events, "PlayerState/Ninjutsu") == [("PlayerState/Ninjutsu", 100, 999)]


def test_a_cast_ends_the_hit_recovery():
    n = 800
    timer = [0] * 260 + list(range(80, 40, -1)) + [1] * CAST + list(range(64, 0, -1))
    timer += [0] * (n - len(timer))
    v = cast(n, 300, hit_timer=timer, health=series(n, 16, (260, n - 1, 14)))
    events = GAME.generate(v)
    assert frames(events, "PlayerDamaged") == [260]
    assert rows(events, "PlayerState/HitRecovery") == [("PlayerState/HitRecovery", 260, 299)]


# ------------------------------------------------------- LevelCompleted

def finished(n, fade, **variables):
    v = blank(n, blackScreen=series(n, 0, (fade, n - 1, 22)))
    v.update(variables)
    return v


def test_without_the_death_sequence_variable_the_boss_is_defeated_on_its_score_step():
    events = GAME.generate(finished(1000, 600, instantScore=steps(1000, (448, 5000), (700, 1000))))
    assert frames(events, "LevelCompleted") == [448]
    assert rows(events, "Screen/LevelEnd") == [("Screen/LevelEnd", 600, 999)]


def test_the_mini_boss_is_defeated_when_its_death_sequence_starts():
    n = 1000
    v = finished(n, 600, instantScore=steps(n, (390, 3000)), ride=series(n, 0, (321, 321, 600), (322, n - 1, 620)))
    events = GAME.generate(v)
    assert frames(events, "LevelCompleted") == [321]
    assert frames(events, "EnemyDefeated") == [321]


def test_the_boss_of_level_1_is_defeated_on_the_hit_41_frames_before_its_death_sequence():
    n = 1000
    v = finished(n, 600, instantScore=steps(n, (448, 5000)), ride=series(n, 0, (321, 321, 600), (322, n - 1, 620)))
    events = GAME.generate(v)
    assert frames(events, "LevelCompleted") == [280]
    assert frames(events, "EnemyDefeated") == [280]


def test_the_samurai_that_closes_a_section_is_not_the_end_of_the_level():
    n = 3000
    mode = series(n, 0, (500, 580, 22), (2600, n - 1, 22))
    score = steps(n, (340, 1000), (2448, 5000))
    events = GAME.generate(blank(n, blackScreen=mode, instantScore=score))
    assert frames(events, "LevelCompleted") == [2448]


def test_a_level_without_a_boss_is_completed_at_the_closing_fade():
    events = GAME.generate(finished(1000, 984, instantScore=steps(1000, (100, 500), (900, 300))))
    assert frames(events, "LevelCompleted") == [984]


def test_a_recording_that_ends_in_play_has_no_level_completed():
    events = GAME.generate(blank(1000, instantScore=steps(1000, (448, 5000))))
    assert rows(events, "LevelCompleted") == []


# ------------------------------------------------------- summary fields

def test_the_summary_counts_points_and_shurikens_during_play():
    n = 400
    v = death(n, 300, 398)
    v["health"] = series(n, 16, (100, 149, 14), (150, 299, 13), (300, 397, 0))
    v["shurikens"] = [50 - (f >= 50) - 8 * (f >= 60) if f < 398 else 50 for f in range(n)]
    v["instantScore"] = steps(n, (20, 200), (30, 100))
    events = GAME.generate(v)
    s = GAME.summary(v, events)
    assert s["HealthLost"] == 16            # 2 + 1 on hits, 13 on the last one
    assert s["ShurikensThrown"] == 9
    assert s["ScoreGained"] == 300
    assert s["EnemiesDefeated"] == 1


def test_the_bar_emptied_by_a_fall_is_not_health_lost():
    n = 400
    v = death(n, 300, 398, cause=43)
    v["health"] = series(n, 16, (300, 397, 0))
    assert GAME.summary(v, GAME.generate(v))["HealthLost"] == 0


def test_the_bonus_tally_is_not_score_gained():
    n = 300
    v = finished(n, 200, instantScore=steps(n, (100, 5000), (250, 1000)))
    assert GAME.summary(v, GAME.generate(v))["ScoreGained"] == 5000
