# Done

## Moved 2026-11-27

### 1. Now
- [x] Perception: Claude on a top-camera frame, structured look() and check(); `claude -p` fallback.
  Measured in `docs/perception.md` (claude-opus-5-5 16/16, ~1.9 s per check).
- [x] Mosaico queries: overview, demo_count, typical_duration, last_run, success_rate, difficulty, feasibility.
  Local stack with the 10 reindeer demos and 3 fake eval runs (`docs/mosaico.md`).
- [x] Voice: ElevenLabs agent created from the tool specs; push-to-talk; events pushed with send_user_message.
  Live mock session worked end to end (tool results must be JSON strings).
- [x] Dashboard: live camera, coverage overlay, plan, conversation, Mosaico card, Stop and Talk.
- [x] One-command demo: `just demo [robot|mock]`.
- [x] Agent polish: turn_timeout -1 (no "are you still there" with push-to-talk silence), max session 1 h, prompt forbids announcing tool calls.
- [x] Voice shutdown: one Ctrl-C or `q` stops the plan and exits (streams aborted, writer not joined).
- [x] GUI review rebuild: MADE stage + rail, activity card, voice pill, theme icon, Stop with icon, tabs, typed messages, one radius family, long-content checks (`docs/gui/review_fixes.md`).
