# when the owner switches the AI off in the match, my recorder (pid given) lets go of the phone and our bot plays
import sys, time, subprocess, cv2
from pathlib import Path
pid, out = sys.argv[1], sys.argv[2]; W = Path('LOGS/watched'); grey, last, t0, seen, since = 0, None, time.time(), 0, None
while time.time() - t0 < 2400:
    time.sleep(1)
    if since and time.time() - since > 5: break            # one grey icon and no green one since, whatever is on the screen (pause menu too)
    P = max((p for d in sorted(W.glob('ai_*'))[-4:] if d.is_dir() for p in d.glob('*.jpg')), key=lambda p: p.stat().st_mtime, default=None)
    if P is None or P == last: continue
    time.sleep(.3); f = cv2.imread(str(P)); last = P
    if f is None or f.shape[:2] != (606, 1280): continue
    b = f[18:46, 126:156].mean((0, 1)); board = b[1] > 70 and b[2] > 70 and b[0] < .6 * b[1]; r = f[24:50, 976:1002].reshape(-1, 3).astype(int); green = ((r[:, 1] > r[:, 0] + 40) & (r[:, 1] > r[:, 2] + 40)).mean(); button = f[14:24, 955:1022].mean() > 120
    if board and button: seen += green >= .1; grey = grey + 1 if green < .1 and seen >= 3 else 0; print(P.name, 'AI plays' if green >= .1 else 'AI IS OFF', round(green, 2), flush=True)
    since = (since or time.time()) if grey else None if board and button else since
    if grey >= 2: break
else: sys.exit('nobody switched the AI off')
print('handing over to our bot', flush=True); subprocess.run(['taskkill', '/PID', pid, '/T', '/F']); time.sleep(1.5)
subprocess.run([sys.executable, '-u', 'GAMEPLAY ENGINE/league.py', out, '--owner-leads'])