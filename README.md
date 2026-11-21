# Mosaico hackathon prep (team `claudeo_bisio`)

Private prep repo for **Physical Education Vol. 1** (Mosaico, Albert School Milan, 27–29 Nov 2026):
teach SO-101 arms three tasks by demonstration, curate the data in Mosaico, train policies,
add ElevenLabs voice. The event work happens in a **separate repo**; this one holds generic
tooling, the rehearsal and notes. Official docs: the Notion *Hacker guide* (Tools & Perks, FAQ,
Exercises).

## Setup (each laptop, before Wednesday 25 Nov)

```bash
git clone git@github.com:beltra/mosaico-hackathon-prep.git && cd mosaico-hackathon-prep
bash scripts/bootstrap.sh      # uv, just, Python 3.12 env (~3-6 GB), .env from .env.example
just doctor                    # everything PASS; WARNs about ssh/keys/arms are expected before the event
```

Linux: add yourself to `dialout` once (`sudo usermod -aG dialout $USER`, then log out/in), or use
`just ports-permission` after plugging the arms. macOS: ports look like `/dev/tty.usbmodemXXXX`.

Bring: laptop + charger, **USB-A ports or a USB-C→A hub** (2 arms + 1 static camera; the wrist camera
also needs a port), headset with mic, water bottle.

## Stack (pinned, see `pyproject.toml`)

| piece | version | why |
|---|---|---|
| Python | 3.12 | lerobot 0.7 needs ≥3.12 |
| lerobot | 0.7.0 `[feetech,dataset,training,viz]` | record / teleop / train / run policies |
| mosaicolabs | git `main` @59bbbde (0.8.0) | `mosaico inject lerobot` exists only on main; PyPI 0.7.0 lacks it |
| av | 15.x (uv override) | lerobot needs <16; the SDK asks ≥17 but only for video topics, which we skip |
| mosaicod (local) | 0.8.0 built from source | ghcr has only 0.7, which SDK main can't talk to |

**At the event, the playground repo's own pins win.** If its SDK/daemon differ, use those for
ingestion and keep ours only for tooling.

## Recipes (`just` lists them)

| step | command |
|---|---|
| ports / cameras | `just find-port`, `just find-cameras` → write into `.env` |
| calibrate | `just calibrate`, then `just check-calibration` (wide gaps, wrist_roll 0–4095) |
| teleop check | `just teleop` |
| record | `just record toys "Put the reindeer, the snowman and the tree in the box" 50 22 10` |
| validate | `just validate data/claudeo_bisio_toys` |
| ingest | `just ingest data/claudeo_bisio_toys claudeo_bisio_toys '{"operator":"gabriele"}'` |
| our data in Mosaico | `uv run python tools/mosaico_summary.py` |
| train locally | `just train data/claudeo_bisio_toys act_toys 30000` |
| cloud box | `just push data/claudeo_bisio_toys`, `just pull act_toys` |
| run policy | `just run-policy outputs/train/act_toys/checkpoints/last/pretrained_model toys "…"` |
| rehearsal | `just mosaico-up && just dryrun` |

## Event-day runbook

**Friday evening (setup only):** clone the playground, `cp .env.example .env` and fill in the
addresses, then `cd laptop && just setup` locally and `cd cloud && just setup` on the server. Save
the `.pem` and SSH config (below). Check that `ssh hackathon` and the Mosaico address work.

```sshconfig
Host hackathon
    HostName <IP-ADDRESS>
    User ubuntu
    IdentityFile ~/.ssh/<your-key>.pem
    IdentitiesOnly yes
    ServerAliveInterval 60
```
`chmod 600 ~/.ssh/<your-key>.pem ~/.ssh/config`

**Per task loop:**
1. Fix the camera positions and **don't move them again** (the policy only sees the cameras).
2. Run 3–5 warm-up episodes, then set `episode_s` a little above the real duration.
3. Record about 50 episodes. **Vary object positions on purpose**, because the judges randomise the setup.
4. `just validate` → fix or redo bad episodes → `just ingest` (prefix `claudeo_bisio_`, rich metadata).
5. `just push` → train on the cloud (ACT, start with 20–30k steps), with a local GPU run as backup.
6. `just pull` → `just run-policy` for 3 trials. Eval episodes are data too, so ingest them with `"eval": true`.

**Rules that bite:**
- Sequence names must be `{TEAM}_{SEQ}`. All teams can see all data, so put nothing private in metadata.
- Record with `--dataset.video=false`, because Mosaico skips video features.
- Data bonus: data must be recorded in the event window, have the required topics, no empty or short sequences, and **no near-duplicates**. `validate` checks all of this.
- Any human touch, reset or teleop during a trial counts as an intervention. Starting the trial or talking to the robot doesn't.
- No voice means 0 out of the 20 voice points.

## Repo map

- `scripts/`: `bootstrap.sh`, `doctor.sh`, `dryrun.sh`
- `tools/`: `video_to_images.py`, `validate_dataset.py`, `mosaico_summary.py`, `check_calibration.py`
- `infra/compose.yml`: local Mosaico (postgres + mosaicod) on `localhost:6726`
- `docs/design.md`: policy, brain and voice plan. `docs/dryrun.md`: rehearsal results and lessons
