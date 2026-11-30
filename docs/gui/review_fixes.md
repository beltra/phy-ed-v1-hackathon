# GUI review fixes: status

State at stop. `uv run pytest -q`: 82 passed. Screenshots in this folder come from
`python -m brain.dashboard --demo` and `--demo-long` (headless Chrome over CDP).

| # | Item | Status | Left / unknown |
|---|------|--------|----------------|
| 1 | Stage + rail layout, activity card, no percentage, "about N s left", last step_started fallback, idle text | done | none |
| 2 | Voice pill, voice_state / mic_level, transient events, Talk toggle + hold Space, Esc, kbd hints, fixed widths | done in code and demo | UNKNOWN: real mic/speaker path (VoiceStateTracker wiring in `brain/voice.py`) never run against ElevenLabs; the 0.4 s drain heuristic is untested on hardware |
| 3 | Stop: StopIcon, 168x64, pointerdown, "Sent" state | done | not tested with a real pointer, only DOM review |
| 4 | Theme icon button, localStorage, ?theme= | done | not checked that localStorage survives reload (only reasoned) |
| 5 | Conversation log, session-only replay, one action line per turn, tags stripped, plain rows | done | replay-from-latest-voice_session only seen with the demo (it publishes voice_session once) |
| 6 | Typed message box | done | Enter-to-send and the error line were not exercised in a browser; /control/say covered by test |
| 7 | Tabs Conversation / Data / Log, new-data dot, "N / 200" | done | none |
| 8 | Mosaico numbers, zero-based bars, difficulty + evidence, "From Mosaico, N sequences" | done | last long-mode data screenshot (after the heading nowrap fix) was not viewed |
| 9 | Feasibility chip, legend hidden without dots, demo coverage TypeError | done | none |
| 10 | Readiness chain + GET /health | done | camera "none" state and voice offline pill only seen in --demo-long, camera-none not seen |
| 11 | Copy | done | skill names derive from `pick_place_*` ids only |
| 12 | A11y: status on the state label only, focus rings, reduced motion, targets >= 44px | mostly done | plan step rows and the tab dot are not targets; not run through a screen reader or contrast tool |
| A | Radii | done | list below |
| B | Text fit, min size 13px, long content | mostly done | see below |

## A. border-radius in dashboard.css
- `--r: 8px`: header buttons (icon, Talk, Stop), kbd, sheets (activity, camera caption, answer, feasibility note), answer thumbnail, composer input and Send.
- `50%`: status dots, plan dots, voice disc, tab new-dot, feasibility chip dot.
- `999px`: voice pill and feasibility chip only.
- The tab underline and stage/rail edges have no radius.

## B. Text fit
- Audit script (scrollWidth/clientWidth, hidden-overflow clip, font size < 13px) run in --demo-long at 1707 and 1440: after fixes it reports only intended clamps (VLM reason clamped to 3 lines with a title tooltip).
- Fixed: chain items truncated at 1440 (widened to 176px), Talk label clipped while listening (208px), camera caption wrapping (allowed to wrap by part), "step 3 of 3" splitting (non-breaking spaces), Data heading wrapping (nowrap).
- Remaining by design: the voice pill truncates a very long agent line with an ellipsis and a title tooltip (full text is in the conversation); a 40+ character single-word skill name breaks mid-word.
- Not checked: 1440 light with long content on the Conversation tab; dark 1707 long.
- Run `--demo-long` to reproduce (long skill names, sentences, numbers 128 / 17/23 / 123.4 s, stale camera, voice not running, Mosaico unreachable).

## Other
- Servers killed; nothing committed. TODO.md item "GUI review fixes" not ticked: the main session decides after review.
- Old screenshots (light-1707, dark-1707, light-1440, dark-1440-details) removed; new names describe the state.

## Follow-up 2026-11-28
- Camera frame anchored to the top of the stage: the letterbox band now sits only below the
  image, where the voice pill is, so the pill no longer covers the picture.
- `--demo-long` feasibility: verdict now matches the long "further right" summary.
- Fixed: the last-check sheet (thumbnail, answer) and the feasibility note (summary, legend) moved
  off the image into a "context" block at the top of the Conversation tab (hidden when empty).
  The stage keeps only a small caption chip (camera source and age), bottom right; it moves to
  the top right when the target is in the lower right (x > 0.6, y > 0.7). The only other stage
  sheet is the activity card (top left). The feasibility chip flips left of the ring at x > 0.6,
  and goes under or over the ring within 12% of the top or bottom edge, so it stays inside the image.
- Screenshots (target at x 0.86, --demo-long): long-light/dark-1707, long-light/dark-1440,
  light-1440-running-demo. Older screenshots in this folder still show the previous stage sheets.
- Not checked: a target at the extreme top or bottom edge (the below/above chip placement was
  reasoned from CSS, not seen); the caption chip can still cover the image bottom-right at 1440.
