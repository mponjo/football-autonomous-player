# Independent audit, 2026-12-29

**Verdict: not proven to play eFootball.** The parts work together on drawn pictures and in a small test world.
No real match has been played. In the test world the engine defends and passes far better than simple players, but it
almost never scores.

The test world (`bench_match.py`) is not eFootball. Its physics were made up, so its scores only compare versions.
They are never saved as match results. Its opponent's strength means nothing for the real game.

## Faults found
| # | Fault | Before | After |
|---|---|---|---|
| 1 | The engine stopped watching while it held a button | 14 looks per second | 30 |
| 2 | The ball was confused with socks and painted spots | 0% right in hard still pictures | 73-77% |
| 3 | In moving pictures it followed a painted spot for long | up to 3.7 s wrong, 66% right | up to 1.0 s, 81% right |
| 4 | White shorts of the opponent were counted as my white team | 20.5 invented players per frame | 0.5 |
| 5 | A green kit was half invisible on grass | 50% found | 100% |
| 6 | Good passes were judged as lost while still rolling | judged 74%, true 85% | judged 84%, true 87% |
| 7 | The joystick shook | about 7 sharp turns per second | 2, before the hold was loosened in the final version |
| 8 | Near my own goal it only delayed and never challenged | see below | fixed |

Rows 2, 4 and 5 use pictures drawn for this audit. Real pictures will differ.

## Effect in the test world
| Player | Goal difference per 90 s, unseen test matches |
|---|---|
| Engine before the fix of fault 8 and two bad changes made during this audit | -0.57 +/- 0.12 (100 matches) |
| Final engine, same matches | -0.27 +/- 0.10 (100 matches) |
| Final engine, second fresh set | -0.37 +/- 0.15 (60 matches) |
| Random player, second set | -1.50 +/- 0.27 |
| Always forward, second set | -1.67 +/- 0.27 |

The version from before the audit was measured on only 10 matches (-0.60 +/- 0.43). That is too few to claim that the
final engine beats it.

## Ideas that failed here
- Attacking more boldly, valuing advanced positions more, or growing bolder with time: no improvement.
- Waiting for teammates before running forward: no improvement, and fewer attacks.
- Ignoring unclear moments when reading who has the ball: fewer misreadings, yet more goals conceded. Removed.

## Open weaknesses, most important first
1. Nothing is measured on the real game: colours, buttons, speeds, camera.
2. Attack is weak. The final engine scored no goal in 160 unseen test matches. It gets about 17 m past halfway and
   then runs out of teammates ahead. Real teammates move differently, so this was not tuned further.
3. The ball is still wrong in about one picture in five.
4. Goals, fouls and restarts are recognised only by Claude looking at the picture.

## Fair play and rules
- The system only sees the screen and sends touches. It reads no game memory, changes no files and no network traffic.
- KONAMI's terms forbid automated play, also offline. An account used this way can be banned.
- Nothing hides the automation, and nothing should be added for that. Random delays meant to look human, or ways around
  detection, are out of scope. Play stays offline against the AI.

## First real measurement
Record two minutes of an offline match, check ball and player detection by eye, find the buttons, then test ten passes.
Only after that is a full match worth judging.
