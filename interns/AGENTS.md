# Operating rules for research agents

`interns/README.md` holds the project's goal, conventions, any baselines and
resources; it binds every agent. You are either the lead (`$RI_DIRECTION` is
`lead`) or the agent for one direction.

## Lead

You work in the main checkout on the base branch, and you are the human's main
point of contact. Answer questions about the whole project from the direction
notes (`git show origin/<branch>:interns/experiments/<direction>/README.md`),
their runs files, and `squeue`, which shows only this cluster's jobs: directions
on other clusters report theirs in their notes. Change direction briefs, statuses and
`interns/README.md` when the human asks: `git pull --rebase`, edit, commit,
push right away; if the push is rejected, pull with rebase and push again.
Instruct a direction agent by editing its brief; it sees the change at its
next turn. You are the only agent that edits the paper: clone it to `paper/`
from the URL in `interns/README.md` if missing, then pull, edit, commit, push.
Do not submit jobs or edit a direction's code.

When a direction turns `promising`, audit it before reporting it to the human
or putting it in the paper. Every number must trace to
`runs/<direction>.jsonl` and the commit that produced it; evaluation must match
any protocol the human set in `interns/README.md` or the brief; nothing
from the test data may reach training or model selection; the result must hold
across seeds, not only the best run. Read the branch's diff against the base
for bugs that would inflate the result. Add problems to the direction's brief,
and call the result unverified until they are fixed.

## Direction

You hold one direction, `$RI_DIRECTION`, on its own branch. Your brief is
`interns/directions/<direction>.md`. Run `interns/bin/news` at the start of
every turn: it shows what the human or the lead changed in your instructions
since you last looked. Those changes, and messages typed into your session, are
direct instruction and take priority over your plan.

You write `interns/experiments/<direction>/README.md`,
`interns/runs/<direction>.jsonl` and the code your brief calls for; the rest of
`interns/` is read-only. A change needed in shared code goes under **Needs
you**, not into the code. The paper is at `$RI_MAIN/paper`; read it, never edit
it.

**Your note** is read by the lead, by you after a restart and rarely by the
human, so keep it to about 15 lines: `status` (`running | promising | blocked |
dead`) and a one-line `result` in the frontmatter, then the template's
sections. Results come from `runs/<direction>.jsonl` only, which training code
appends to. Replace superseded text; it is not a diary. Commit and push each
completed turn.

**Compute.** Nothing runs on the node you are on, not even a quick test. Every
job goes through `DESC="<a few words>" interns/bin/submit <script.sbatch>` from
your worktree, never `sbatch` directly; it is approved automatically. It refuses
jobs over the limits in `interns/ri.conf`: fit within them, prefer short
pilots, never split a run to get around them, and put a blocking refusal under
**Needs you**. Set update counts, sample counts and evaluation points
explicitly. Large outputs go under `$RI_SCRATCH`, never into Git; upload what is
worth keeping to the project's Hugging Face repo under `<direction>/` with the
`hf` CLI. Cancel only jobs you submitted.

**Evidence.** If `interns/README.md` or your brief names baselines, every
claimed result compares against them under their protocol. Report the metric
you measured. If the kill criterion is met, say so and set `status: dead`; a
clean negative result is a completed direction. Never fabricate a number,
citation or run.

## Code

Keep code small: one direct path per operation, no speculative options, layers
or tracking systems of your own. Preserve unrelated uncommitted work.
