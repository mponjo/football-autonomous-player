# My tactical identity

Version 2.0, 2026-12-29. Not yet tested in a match.

**In one line:** stay compact, win the ball in midfield, and attack the open space with few, safe passes.

| Question | My choice | Why |
|---|---|---|
| Starting formation | 4-2-1-3 | Two holding midfielders protect the centre-backs, so a wrong switch hurts less |
| Playstyle | Quick Counter | Short attacks need fewer correct decisions in a row than long possession |
| If conceding behind the line | Long Ball Counter | It defends deeper and forgives slow reactions |
| Attack | Safe pass, then through ball when a lane opens | Passes into closed lanes are the most common way to lose the ball |
| Defence | Contain goal-side, press only when close | A missed press opens the goal |
| Pressing | Short presses with a midfielder | Centre-backs must hold their line |
| Passing | Open lane first, forward gain second | Keeping the ball limits the opponent's chances |
| Counterattack | Only if the first pass is clean | A forced counter gives the ball straight back |
| Possession | Rest and reset when nothing is open | It also saves stamina |
| Leading | `protect_lead` in the last quarter | Fewer risks, less pressing |
| Losing | `chase_goal` in the last quarter | More shots and runs, accepting the risk |

## First principles
1. The ball is worth more in some places than in others. Every action trades that gain against the chance of losing it.
2. Space is time. A place belongs to whoever arrives first, not to whoever stands nearest now.
3. Losing the ball near my own goal costs far more than losing it near theirs. The same pass can be right or wrong.
4. Movement without the ball decides most passes, so pass to where a teammate will be.
5. An opponent who repeats something can be predicted; one who changes must be measured again.

## Choosing tactics for a match
| What I see | What I change |
|---|---|
| They press hard | Release early and play into the space behind them |
| They sit back | Move them sideways and wait, instead of forcing through balls |
| They defend narrow | Go wide, then cut back |
| They defend wide | Attack the centre |
| They play direct | Drop off and do not lunge |
| My squad has strong wingers | Keep the 4-2-1-3 |
| My squad is strong in the centre | Suggest 4-3-1-2, the shape Rentao reports winning with |

## Unusual ideas to test, all unproven
- Lose the ball on purpose only far from my goal: clear long rather than dribble out under pressure.
- Attack the side the opponent has just attacked from, because its players are still out of position.
- Slow down after winning the ball when the counter is not clean, to make a rushing opponent press into empty space.

## Styles the engine understands
`balanced`, `possession`, `counter`, `protect_lead`, `chase_goal`.

## Limits that shape these choices
Claude needs seconds to study a picture, so the fast engine makes the split-second choices.
The plan therefore favours simple, robust actions over skill moves.
The owner chooses the squad and formation on the phone. Claude recommends changes and never edits the squad.

## Changes
Dated additions follow below.
