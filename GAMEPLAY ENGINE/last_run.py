"""The last run before a goal: my man stands in front of the runner, 2-9 m off. Is he beaten 2.5 s later? The bot against the game's AI.

python last_run.py [trace.jsonl ...]      without names: the bot's last four long matches
"""
import math
import sys
from pathlib import Path
import numpy as np
from match_review import load, ROOT, TRACES
own = lambda r: (0 if r['s'] > 0 else 105, 34)
def look(files):
    out = []
    for f in files:
        R = [r for r in load(f) if 'b' in r and 'me' in r]; last = 0; j = k = 0
        for i, r in enumerate(R):
            if r['p'] != 'defend' or r['t'] - last < .5: continue
            o = own(r); D = math.dist(r['b'], o); d = math.dist(r['me'], r['b'])
            if not 18 < D < 45 or not 2 < d < 9: continue
            u = ((o[0] - r['b'][0]) / D, (o[1] - r['b'][1]) / D)
            front = (r['me'][0] - r['b'][0]) * u[0] + (r['me'][1] - r['b'][1]) * u[1]
            if front < 1: continue
            a = next((q for q in R[i:i + 14] if .45 < q['t'] - r['t'] < .8), None); z = next((q for q in R[i:i + 60] if 2.4 < q['t'] - r['t'] < 3), None)
            if a is None or z is None: continue
            dt = a['t'] - r['t']; back = ((a['me'][0] - r['me'][0]) * u[0] + (a['me'][1] - r['me'][1]) * u[1]) / dt
            if math.dist(a['me'], r['me']) / dt > 10: continue     # another man was given to me
            come = ((a['b'][0] - r['b'][0]) * u[0] + (a['b'][1] - r['b'][1]) * u[1]) / dt
            won = z['p'] == 'attack'; D1 = math.dist(z['b'], o); D2 = min(math.dist(q['b'], o) for q in R[i:i + 70] if q['t'] - r['t'] < 6 and q['p'] == 'defend')
            last = r['t']
            out.append((d, front, back, come, won, not won and math.dist(z['me'], o) > D1, D - D1, D2 < 14, math.dist(a['me'], r['me']) / dt))
    return np.array(out, float)
W = [f for f in sorted((ROOT / 'LOGS/watched').glob('ai_*.jsonl')) if f.stat().st_size > 5000]
X = {'AI ': look(W), 'bot': look([Path(p) for p in sys.argv[1:]] or [f for f in sorted(TRACES.glob('*.jsonl')) if f.stat().st_size > 200_000][-4:])}
for n, a in X.items():
    print(n, len(a), f'| moves towards own goal {np.median(a[:, 2]):+.1f} m/s, the ball {np.median(a[:, 3]):+.1f}, his speed {np.median(a[:, 8]):.1f} | 2.5 s later: won {100 * a[:, 4].mean():.0f}%, beaten {100 * a[:, 5].mean():.0f}%, ball {a[:, 6].mean():+.1f} m nearer | within 14 m of goal in 6 s {100 * a[:, 7].mean():.0f}%')
A = np.vstack([np.c_[a, np.full(len(a), i)] for i, a in enumerate(X.values())])
rel = A[:, 2] - A[:, 3]                       # minus: he goes at the ball faster than it comes
print('by what he does while the ball comes (over 1 m/s): back speed minus ball speed')
for who in (0, 1, 2):
    for lo, hi, w in ((-99, -5, 'runs at him     '), (-5, -2, 'closes in       '), (-2, 1, 'goes back with him'), (1, 99, 'drops faster    ')):
        q = A[(A[:, 3] > 1) & (rel > lo) & (rel <= hi) & ((A[:, 9] == who) | (who == 2))]
        if len(q) > 5: print(['AI  ', 'bot ', 'both'][who], w, len(q), f'won {100 * q[:, 4].mean():.0f}%  beaten {100 * q[:, 5].mean():.0f}%  nearer {q[:, 6].mean():+.1f}  danger {100 * q[:, 7].mean():.0f}%')
print('by distance'); 
for who in (0, 1):
    for lo, hi in ((2, 3.5), (3.5, 6), (6, 9)):
        q = A[(A[:, 0] >= lo) & (A[:, 0] < hi) & (A[:, 9] == who)]; print(['AI ', 'bot'][who], lo, hi, len(q), f'won {100 * q[:, 4].mean():.0f}%  beaten {100 * q[:, 5].mean():.0f}%  nearer {q[:, 6].mean():+.1f}  danger {100 * q[:, 7].mean():.0f}%  back {np.median(q[:, 2]):+.1f} ball {np.median(q[:, 3]):+.1f}')