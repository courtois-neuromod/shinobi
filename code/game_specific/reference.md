**This dataset's events are less well characterised than those of a game with a public
RAM map.** There is none for Shinobi III, and roughly half the entries in its `data.json`
are background/palette scratch (`backTree`, `backbrush`, …) with no gameplay meaning.
Everything below is read from the counters `health`, `lives`, `shurikens`, `ninjitsu`
and `instantScore`, the player's animation state `status`, the screen mode `blackScreen`,
the counter `hit_timer` and the (misnamed) `ride` variable.

### On-screen visibility

The game has no object visibility at all: nothing in the available RAM map locates enemy
objects, so `EnemyDefeated` is read from the steps of the score.

### Screens

| Row | Meaning | Detection |
|---|---|---|
| `Screen/Gameplay` | The player controls the character in the level. | `blackScreen` 0 or 40 (40 is the scroll lock of an enemy wave, not a black screen), and the 217 frames of a ninjutsu cast (`status` 64), during which `blackScreen` is 20 but the level stays on screen |
| `Screen/Death` | The death sequence, no control. | from the frame `health` reaches 0 to the life loss, 56-439 frames, and the frame after it when the recording has one (`blackScreen` 21) |
| `Screen/LevelEnd` | The end-of-level sequence, no control. | the fade running to the end of the recording (`blackScreen` 22 or 62): 192 to 510 frames of ROUND CLEAR tally on level 1 (median 407), 15-17 frames on levels 4 and 5 and in the five level-1 repetitions recorded up to the end of the first section (sub-04 ses-010) |
| `Screen/Transition` | Between two sections of a level. | fade out and in (22 or 62 then 20, 78-85 frames). The row follows `blackScreen`: the play area is back at full brightness 4 to 6 frames before the end of the row, the HUD on its last frame, and the player answers the buttons from 16 frames before it (the player moves inside the row in 159 of the 529 transitions). |
| `Screen/GameOver` | The last life is lost. | `blackScreen` 21 with `lives` < 0 on the frame after the loss of the last life. 10 repetitions end on the loss of the last life; the recording has that one more frame in 6 of them and stops on the life-loss frame, which is `Screen/Death`, in the other 4. A repetition is one life: the GAME OVER screen itself is not recorded. |

### Events

The events read from a counter are written on frames of `Screen/Gameplay` only. Outside
play the game moves the same counters without an event: on the frame a life is lost it
refills `health` and resets `shurikens` to 50, and during the ROUND CLEAR tally of level 1
it adds the bonus to the score in steps of 500 and 1000 and awards lives.

| Event | Description | Detection |
|---|---|---|
| `PlayerDamaged` | Hit; the health bar decreased. | `health` decreases (by 1 in 883 rows, 2 in 1,181, 3 in 22: the flame of the hovering enemy of level 4), except for the drop to 0 that starts a death, which is the death rather than a hit. |
| `HealthGained` | Collected a health item. | `health` increases. |
| `PlayerDied/Enemy` | Health drained by enemy hits. | The player's animation state (`status`, $FF415A) enters **41**, on the frame `health` reaches 0: the player collapses in the play area, 1 or 2 health left before the last hit. A point event; the sequence that follows is the `Screen/Death` row. |
| `PlayerDied/Fall` | Fell into a pit or into water. Durational. | `status` enters **43**, on the frame `health` reaches 0: the health bar is emptied in one frame, usually from full. The game does this when the player is about 150 px below the picture, 22-47 frames (median 23) after the sprite left it. The row runs to the life loss and lasts 359 frames (56-175 in 9 falls), or to the end of the recording when it stops first. 30 of the 102 falls begin 47-82 frames after a hit (16) or a knock-back that cost no health (14): the player was pushed off by an enemy. |
| `LifeGained` | Picked up an extra life. | `lives` increases. |
| `EnemyDefeated` | Defeated an enemy. **Untyped.** | `instantScore` rises by a kill value: **200** (basic enemies), **250** (red ninja, level 1), **300** (mortars and machine guns of level 5; winged ninja and soldier on a glider of level 4), **350** (basket-heads, level 1), **500** (anti-riot cop of level 5, hovering ninja of level 4), **700** (armoured samurai, level 1), **1000** (the samurai that closes the first section of level 1), **3000** (the mini-boss that closes level 5), **5000** (the boss of level 1). The row is on the frame of the step, which is the frame of the hit, except for the two bosses: their score is added at the end of the death sequence, and the row is where `LevelCompleted` is. Steps that are not one kill: see below the table. |
| `ProjectileAppeared/Shuriken` | Threw a shuriken. | `shurikens` decreases by 1 (by 2 or 3 on 4 frames: one row), or rises by 4: a pick-up of 5 and a throw on the same frame (14 frames; B is pressed on that frame and the item's 10 points are added), which gives this row and an `ItemCollected/Shurikens` row. |
| `ProjectileAppeared/ShurikenSpread` | Threw the fan of eight shurikens of a double jump. | `shurikens` decreases by 8. One row for the eight. |
| `ItemCollected/Shurikens` | Picked up shurikens. | `shurikens` increases (items of 5, 20 and 25). The amount is not carried on the row; it is recoverable from `shurikens` in the repetition's `_variables.json`. |
| `ItemCollected/Ninjutsu` | Picked up a ninjutsu item. | `ninjitsu` increases during play: one more cast on the counter (2 rows). |
| `PlayerState/Ninjutsu` | The lightning ninjutsu: the cast and the shield it leaves. Durational. | From the first frame of `status` **64**, which is the frame of the A press (the cast lasts 217 frames; the `ninjitsu` counter drops 2 frames after the cast ends), to the end of the shield. The shield is drawn around the player one frame in four; its end is not a recorded variable. It takes four hits: a hit it takes reloads `hit_timer` from 0 to 64 without a drop of `health`. The row ends on the first of: the fourth of them; the frame before the first drop of `health` (a death, or a hit the shield no longer took); the last frame before a `Screen/Transition` or the `Screen/LevelEnd`, the shield not passing to the next section (sub-06 ses-001 run-02, level 1: drawn up to the first frame of the fade, never after) and last drawn within 3 frames of the start of the closing fade (the fade of level 5 can freeze on a shield frame); the end of the recording. 8 casts in the dataset, ending 6 at the end of the level, 1 on the fourth hit, 1 on the section change. |
| `PlayerState/HitRecovery` | The game's post-hit counter, during which the player flashes. | Non-zero run of `hit_timer` ($FF4165 -- the byte at raw offset $FF4164 of the word-swapped work RAM) that begins within 3 frames of a `PlayerDamaged`: 80 → 0 one per frame (81-82 frames), or 64 held for 39-42 frames and then → 0 (102-104 frames); in 6 rows of level 5 the counter holds a value for 18 to 42 frames on the way (98-128 frames), and 1 row of level 1 is 80 frames. Runs from 48 (knock-backs costing no health) and the 25-frame idles at 1 are ignored. Cut where `health` reaches 0 and where a ninjutsu cast starts: the cast freezes the counter and the player stops blinking (5 rows). |
| `PlayerState/Normal` | Shinobi's single form; present so that every dataset has a form for every frame of play. | One row per stretch of frames on which the player is alive (outside `Screen/Death` and `Screen/GameOver`). |
| `LevelStarted` | A gameplay attempt began. | Frame 0. |
| `LevelCompleted` | The player's last action of a finished level. | A finished level ends the recording on its closing fade (`Screen/LevelEnd`). The event is the last hit on the enemy that closes the level. The score of the boss of level 1 and of the mini-boss of level 5 is added at the end of their death sequence, which starts when the (misnamed) `ride` variable goes from 0 to 600 (first explosion drawn 4 frames later, 252 of the 260 level-1 recordings). Level 1: the event is 41 frames before that start, on the last hit; the boss flashes white on alternate frames over the 19 frames after the hit and stands 21 more, the same in 260 of 260 recordings. Level 5: the event is the start of the sequence, 0 to 7 frames after the last hit, which has no fixed delay. The score is added 168 frames after the event in level 1 and 65-73 in level 5, and the fade starts 320-321 frames after it in level 1 and 307-315 in level 5; the player keeps control until the fade. In the five level-1 repetitions recorded up to the end of the first section (sub-04 ses-010) it is the step of 1000 of the samurai, on the hit, 160 frames before the fade. Level 4 has no such enemy: the event is the start of the fade, when the player leaves the section. |

Score steps that are not one kill:

- **Smaller steps are not kills**: 10 to 60 for an item, 120 for a crate, and 60, 100 or
  180 for a heart picked up with a full health bar (below full health a heart gives 20
  points and a `HealthGained`).
- **In level 4 a step of 100** is a steam vent on a pipe destroyed by the player's attack
  (745) or a heart picked up with a full health bar (80): neither is an enemy and neither
  has a row.
- **A step of 200 or more outside the table** is two score events on one frame: two rows
  when it is the sum of two kill values (600: 4), one row otherwise (210 to 320: 25, a
  kill with an item or a crate in 24). The step of 240 of sub-06 ses-008 run-01 level 4,
  frame 14145, is two crates of 120: its row is not a kill, and the score does not show it.
- **Two kills on one frame whose sum is itself a kill value** are one row: 1 found (sub-04
  ses-001 run-03 level 5, frame 1375: 300 + 200 = 500). It is the only one of the 2,559
  steps of 500, 700 or 1000 where the game's table of objects, read from the work RAM of
  every recording (it is not among the variables), has two enemies hit on the frame. That
  table shows no hit for 1 % of the kills (223 of 22,380), so other cases cannot be
  excluded.

### Known limitations

- **No `EnemyOnScreen` / `Enemy_counter`.** Nothing in the available RAM map locates
  enemy objects.
- **`EnemyDefeated` is untyped.** The value of the step tells classes of enemies apart
  (see the row above) but is not carried on the row; it is recoverable from
  `instantScore` in the repetition's `_variables.json`.
- **The end of the ninjutsu shield is inferred** (see `PlayerState/Ninjutsu`).
- **The steam vents of level 4** (745 destroyed, 100 points each) have no row: they are
  not counted as enemies.
- **A fall that follows a knock-back** is `PlayerDied/Fall`; a `PlayerDamaged` in the 82
  frames before it marks the 16 that follow a hit; the 14 knock-backs have no marker.
- The cause of `PlayerDied/*` comes from the death state of `status`, which takes no
  other value at any other time; checked on rendered frames for every death. The game has no level
  timer, so there is no   `PlayerDied/Timeout`, and no other death occurs in levels 1, 4 and 5.

### Controller actions

| Event | Genesis |
|---|---|
| `Action/Left`, `Action/Right`, `Action/Up`, `Action/Down` | D-pad |
| `Action/Jump` | `C` |
| `Action/Attack` | `B` |
| `Action/Ninjutsu` | `A` |
| `Action/Start` | `START` |
| `Action/Select` | `MODE` |

### Repetition outcomes

`Outcome` is `failed` if the player's `status` entered a death state and `cleared` if it
never did: "was the life lost", the only signal the RAM map supports. A repetition is
one life. The cause of a failure is the `PlayerDied/*` event. A recording that stopped
in the middle of play (`interrupted` in the other games) would read `cleared`; the
dataset has none: every `cleared` repetition has a `LevelCompleted` event.

### Provenance

No public RAM map exists for Shinobi III; everything here is derived from counters whose
meaning is unambiguous and from the player's animation state.
