# B6 pilot: the agent editor's answers to the critic's editor choices

`b6_editor_choices.py` is the round-three step after `b6_agent_runs.py` makes an agent-driver cut. Luigi's critic marks
some findings as the editor's call (`editor_choice`): it never applies them itself and never asks the person. Here the
job's blind editor answers them, and the script carries each answer to Luigi over the real path.

1. `list <key>`: renders the cut again if `finish` removed its render (some editor choices only show on a rendered
   revision), calls `inspect_revision`, and writes `WORK/report_agent/<key>.choices.json`: each choice with its
   message, objects and repair, plus the contact sheets. `--no-render` skips the render (render-based choices are then
   missing).
2. The blind editor (a subagent that sees only its job's spec, material, contact sheets and choices) writes
   `[{id, act: send|dismiss, why}]`.
3. `apply <key> <decisions.json>` (absolute path): a dismissal goes through `inspect_revision(dismiss=...)`; a send
   goes through `propose_change` with the repair's own ops, then waits for the render and inspects again. Each
   answer and Luigi's reply, errors included, go into the job's state file (`choices_answered`).
4. `newrun <key>`: `start_edit_run` with `new: true`. Luigi advises this once a run's 20 minutes are used. While a
   change still waits for the person, it is refused (`approval_required`), and only the person can start the new run.

Work folder: `b6_agent_runs.WORK`, with jobs files in `WORK/jobs1` and a private render cache in `WORK/cache`.
Round three's results are in docs/B6_PILOT_FIXES.md.

Not kept: the round-three script that mapped the blind specs' line ids from the round-two ingest onto a fresh one. It
was a one-off for re-ingesting the same files.
