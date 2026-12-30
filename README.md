# Football Autonomous Player

> [!IMPORTANT]
> **NB: the game pictures are not included. Read this before you download.**
> The bot recognises buttons and words by comparing them with pictures of the game. Those pictures belong to KONAMI, so they are not published here. **After a download, the bot cannot play a match** until you create your own pictures on your own phone. You can still read the code and run the tests listed in [How to Run](#how-to-run).

An experimental agent that watches a football game on an Android phone, makes its own decisions and controls the game by touch, for research in real-time computer vision and decision making.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/Status-Experimental-orange)
![License](https://img.shields.io/badge/License-MIT-green)

> **Read this first.** KONAMI's terms of use forbid automation software, including in offline matches. An account used with this software can be banned. This repository is published to study the engineering, not to encourage use against the terms. It is not affiliated with or endorsed by KONAMI. "eFootball" is a trademark of its owner.

## Overview

The agent receives live video from a phone, reads the small map and the button labels, builds a picture of the match, chooses an action and sends touches. It only sees the screen and only sends touches. It does not read game memory, change files or touch network traffic.

The project also records how the game's own AI plays, so that decisions can be compared with that example.

## Project Purpose

- Study a real-time agent under noise, delay and incomplete information.
- Compare hand-written decision rules with behaviour learned from observation.
- Practise honest evaluation of a system that often loses.

## Key Features

- **Live video and two-finger touch** over the scrcpy protocol.
- **Perception** of players, ball, small map and button words.
- **Decision engine** that weighs the gain of each option against the chance and cost of losing the ball.
- **Prediction** of who reaches a space first.
- **Opponent model** that reports how certain each habit is.
- **Learning tools:** match review, scorecards, imitation of observed passes, and fair comparisons between tactics.
- **Safety guard:** offline matches against the computer only, no purchases, an immediate stop button, and a pause when the picture is unclear.
- **Optional MCP bridge** that lets Claude observe and direct a session.
- **Test bench:** a small invented football world for testing without a phone.

## System Architecture

```
Android phone ──video──> scrcpy_manager ──> perception (vision, radar, tracking)
      ▲                                                │
      │                                           game_state
      │                                                │
      │                         decision_engine <── opponent model, playbook, strategy
      │                                                │
      └──touch── touch_controller <── action_controller ──> verification ──> learning
                                                       │
                              DASHBOARD (tkinter)  ·  bridge (MCP, optional)
```

## Technologies Used

- Python, NumPy, OpenCV (headless), PyAV and Pillow
- Android Debug Bridge and [scrcpy](https://github.com/Genymobile/scrcpy) (installed separately)
- Model Context Protocol Python SDK
- tkinter

## Project Structure

| Path | Purpose |
|---|---|
| `AUTOMATION/` | Phone link, touch control, MCP bridge and tests |
| `GAMEPLAY ENGINE/perception/` | Reads the picture |
| `GAMEPLAY ENGINE/decision_engine/` | Predicts and decides |
| `GAMEPLAY ENGINE/learning/`, `opponent/` | Learning and opponent model |
| `GAMEPLAY ENGINE/autoplay.py` | Plays a match without Claude |
| `GAMEPLAY ENGINE/watch.py`, `live.py` | Observes a match and learns from it |
| `DASHBOARD/` | Desktop control panel |
| `CONFIG/` | Settings and phone profiles, without device identifiers |
| `KNOWLEDGE BASE/`, `RESEARCH SOURCES/` | Football research notes with sources |
| `PERFORMANCE ANALYTICS/` | Audit and stress-test reports |

Empty folders such as `LOGS/` and `TRAINING_LIBRARY/` are filled on your own computer.

## Installation Requirements

- Windows 10 or 11, 64-bit
- Python 3.12 or newer
- An Android phone with USB debugging, plus ADB and scrcpy
- Your own reference pictures of the game's buttons (see below)

## Installation Instructions

```powershell
git clone https://github.com/mponjo/football-autonomous-player.git
cd football-autonomous-player
.\START.bat
```

The first start creates the environment and installs `requirements.txt`.

**This repository does not play a match as it stands.** The button and word templates come from the game's artwork, so they are not published. The code expects them in `GAMEPLAY ENGINE/perception/screens` and `GAMEPLAY ENGINE/perception/words`.

## Configuration

| File | Contents |
|---|---|
| `CONFIG/settings.json` | Video quality, minimum battery and session length |
| `CONFIG/gameplay_preferences.json` | Offline matches only, purchases off, formation and style |
| `CONFIG/device_config.json` | Active phone. The serial number is filled in locally and must not be published |
| `CONFIG/control_mapping.json` | Button positions, empty until they are verified |

## How to Run

Tests that need neither a phone nor game pictures:

```powershell
.venv\Scripts\python.exe AUTOMATION/tests/test_engine.py
.venv\Scripts\python.exe AUTOMATION/tests/test_intelligence.py
.venv\Scripts\python.exe AUTOMATION/tests/test_audit.py
.venv\Scripts\python.exe AUTOMATION/tests/test_live.py
.venv\Scripts\python.exe AUTOMATION/tests/test_phones.py
.venv\Scripts\python.exe AUTOMATION/tests/test_bridge_offline.py
```

`START.bat` opens the dashboard. The bot starts only after a confirmation, and only when the pause menu shows that the match is against the computer.

## How It Works

1. **Observe:** decode the video and find the map, players, ball and buttons.
2. **Interpret:** follow objects between frames and estimate possession, space and danger.
3. **Predict:** estimate who reaches each place first.
4. **Decide:** compare passes, runs, shots and defensive moves by expected value.
5. **Act:** convert the choice into touches.
6. **Verify and learn:** check what happened and record it for later review.

## Screenshots / Demonstrations

No game screenshots or recordings are published, because the images belong to KONAMI.

## Current Development Status

**Experimental and not competitive.** In offline matches against the computer on a real phone, the bot won at beginner level, including 5-0 and 4-0. At the highest level tried, Legend, it lost most matches, some of them 0-6 and 0-7, with a few 0-0 draws.

On 30 December 2026 the six test files listed above passed in a clean copy. In the same copy, `test_strategy.py`, `test_watch.py` and `test_player.py` each had one failure. The failing case in `test_watch.py` needs an unpublished game picture. The other two appear to need locally recorded data.

## Future Improvements

- A tool that helps each user create the reference pictures.
- Tests that skip themselves when local data is missing.
- Better attacking decisions against strong opponents.
- An environment made for research, instead of a commercial game.

## Limitations

- Perception depends on the phone, the game version and the button layout.
- The audit found that detection of the ball is still wrong in a noticeable share of difficult pictures.
- Results in the invented test world do not predict results in the real game.

## Security Considerations

- Do not use this software in online matches or against other people.
- There is no function to hide automation or avoid detection, and none will be added.
- USB debugging gives strong control over a phone. Turn it off when it is not needed.
- Screenshots and logs can show a game user ID or a device serial number. They are excluded from Git.

## License

The code is released under the [MIT License](LICENSE). The licence covers this code only. It gives no rights to the game, its images or its trademarks.
