# AGENTS.md

LiveTalking is the GPU renderer of an AI live-commerce host. The orchestrator lives in `/home/ja/cyber-xiaoya-live` on this machine (GitHub: `reed6868/cyber-xiaoya-live`). The orchestrator streams speech audio and action requests to LiveTalking, and LiveTalking streams back lip-synced video. Task worktrees live under `/home/ja/wt/`, so use absolute paths for anything outside your own repo.

## Read before you work

- Read `/home/ja/cyber-xiaoya-live/docs/GOALS.md` before any task. It holds the goal, the success criteria, the constraints, and the invariants. The invariants that LiveTalking owns keep property tests in `tests/`.
- Read `/home/ja/cyber-xiaoya-live/docs/TEAM.md` before you start, review, or brief a task. It defines how Claude, the architect, and pi, the coder, work together.

## Keep this repo mergeable with upstream

Upstream is `lipku/LiveTalking`. Make the smallest change that meets the brief, in the file that already owns the behavior. This repo is Apache-2.0, so bring in no code from cyber-xiaoya-live, which is AGPL-3.0.

## Pipeline

Each session is one `BaseAvatar` in `avatars/base_avatar.py`. A TTS plugin in `tts/` turns text into 16 kHz PCM, cut into 20 ms frames. `BaseASR` in `avatars/audio_features/` extracts audio features despite its name. `BaseAvatar.inference` runs lip sync in batches. `process_frames` pastes the faces back and sends each video frame, with its two audio frames, to an output in `streamout/`. `server/session_manager.py` owns the sessions, and `server/routes.py` owns the HTTP routes.

## Contract with the orchestrator

The orchestrator's LiveTalking renderer depends on the endpoints below. Change an endpoint only together with that renderer.

- Existing endpoints: `POST /human`, `POST /humanaudio`, `POST /interrupt_talk`, `POST /set_audiotype`, and `GET /sse`, which emits sentence `start` and `end` events at handoff.
- `WS /ws/audio` streams PCM in, with JSON `begin`, `end`, and `interrupt` messages in order on the same socket. `GET /actions` and `POST /action` play pre-made clips with lip sync.

## Run and test

- Create the environment with `uv venv .venv --python 3.12`. Install the PyTorch build for the host's CUDA version with `uv pip`, using the versions in `README.md` section 1.1, then run `uv pip install -r requirements.txt`. Conda is not installed on this machine.
- This machine's GPU, a GeForce GT 625, cannot run current PyTorch. Unit tests run here. Rendering runs on a GPU host.
- Download `wav2lip.pth` and the `wav2lip256_avatar1` avatar as `README.md` section 2.1 describes. Neither is in git.
- Run the server with `python app.py --transport webrtc --model wav2lip --avatar_id wav2lip256_avatar1`, then open `http://<host>:8010/index.html`.
- For live commerce with MuseTalk on an RTX 4090, start with `--batch_size 8`. First audio waits for one batch of audio, which spans 320 ms for eight video frames. Inference at batch size 8 runs at about 2.5× real time.
- Run the tests with `python -m unittest discover -s tests`.
- Write code, comments, commits, and docs in English.
