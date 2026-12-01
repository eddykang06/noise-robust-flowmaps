#!/usr/bin/env bash
# host.sbatch: the host job. Submit it with interns/bin/host, which sets its
# name, partition, time and resources from the config.
#
# On the project's tmux server it keeps the lead agent in session `lead`, in the
# main checkout if this is the project's LEAD_CLUSTER (read from origin/$BASE
# each cycle), and relaunches any agent that has exited to its shell.
# Every 30 seconds it fast-forwards the main checkout to origin/$BASE, then for
# each brief interns/directions/<direction>.md with `status: active` meant for
# this cluster, makes sure session <direction> runs the agent in .wt/<direction>
# (opening the direction first if needed), and retypes $PROMPT if the agent's
# screen has not changed for NUDGE_MIN minutes. Any other agent is stopped:
# its brief was paused, deleted, renamed or moved to another cluster.
# On start it queues its own successor, which runs once this job ends for any
# reason (time limit, node failure, cancellation); agents resume with
# $AGENT_RESUME. `scancel -n $NAME-host` stops both.
set -uo pipefail
unset TMUX
. interns/bin/lib.sh
CYCLE=30   # seconds

others=$(squeue -h -u "$USER" -n "$NAME-host" -t RUNNING -o %i | grep -vx "$SLURM_JOB_ID" || true)
[[ -z $others ]] || die "another $NAME-host is already running: $others"
mkdir -p "$(dirname "$HOSTFILE")" && hostname > "$HOSTFILE"
[[ -n $(squeue -h -u "$USER" -n "$NAME-host" -t PENDING -o %i) ]] || host_job "$SLURM_JOB_ID" >/dev/null

field() {  # field <direction> <key>: a frontmatter value of its brief on origin/$BASE
  git show "origin/$BASE:interns/directions/$1.md" 2>/dev/null \
    | sed -n "s/^$2:[[:space:]]*//p" | head -n1 | tr -d '\r"'"'" | sed 's/[[:space:]]*$//'
}

log() { echo "$(date -u +%FT%TZ) $*"; }

# launch <direction> <dir> <prompt> <START|RESUME>: run its agent in tmux session
# <direction>. Only a new agent starts fresh; any other resumes its conversation
# and, if it cannot, stays down (logged each cycle) rather than lose it.
launch() {
  local env p cmd="AGENT_$4"
  env="export RI_DIRECTION=$1 RI_MAIN=$(printf %q "$MAIN") RI_SCRATCH=$(printf %q "${SCRATCH:+$SCRATCH/$1}")"
  p=$(printf %q "$3")
  tmux new-session -d -s "$1" -c "$2" || return
  tmux send-keys -t "=$1:" "$env; ${!cmd} $p" C-m
  log "started $1 (${4,,})"
}

alive() {  # alive <direction>: its agent runs; a session left at a bare shell is removed
  local cmd; cmd=$(tmux list-panes -t "=$1:" -F '#{pane_current_command}' 2>/dev/null) || return 1
  [[ $cmd != "$(basename "$(tmux show -gv default-shell)")" ]] && return
  tmux kill-session -t "=$1"; log "$1 had exited"; return 1
}

start() {
  local s=$1 wt="$WT/$1" how=RESUME
  alive "$s" && return
  [[ -d $wt ]] || { "$RI_BIN/open" "$s" || return; how=START; }
  git -C "$wt" merge -q --no-edit "origin/$BASE" || git -C "$wt" merge --abort
  launch "$s" "$wt" "$PROMPT" "$how"
}

STARTED=$(git rev-parse --path-format=absolute --git-path ri-lead-started)
declare -A screen idle   # per agent: last screen checksum, seconds unchanged
nudge() {
  local s=$1 now
  (( NUDGE_MIN > 0 )) || return
  now=$(tmux capture-pane -p -t "=$s:" | cksum)
  if [[ $now == "${screen[$s]:-}" ]]; then idle[$s]=$(( ${idle[$s]:-0} + CYCLE )); else idle[$s]=0; fi
  screen[$s]=$now
  if (( idle[$s] >= NUDGE_MIN * 60 )); then tmux send-keys -t "=$s:" -l "$PROMPT"; tmux send-keys -t "=$s:" Enter; idle[$s]=0; log "nudged $s"; fi
}

while true; do
  timeout 60 git fetch -q origin   # a hung fetch must not stall the loop
  git merge -q --ff-only "origin/$BASE" 2>/dev/null
  active=" "
  lead=$(git show "origin/$BASE:interns/ri.conf" | sed -n 's/^LEAD_CLUSTER=//p' | tr -d '\r')
  if [[ $lead == "$CLUSTER" ]]; then   # one lead per project
    active+="lead "
    if ! alive lead; then   # the lead starts fresh once, so it never takes over a human's conversation here
      how=RESUME; [[ -f $STARTED ]] || { how=START; touch "$STARTED"; }
      launch lead "$MAIN" "You are the lead agent. Read interns/AGENTS.md and follow it." "$how"
    fi
  fi
  while read -r f; do
    s=$(basename "$f" .md)
    [[ $f == *.md && $s =~ ^[a-z0-9][a-z0-9-]*$ ]] || continue
    c=$(field "$s" cluster)
    [[ (-z $c || $c == "$CLUSTER") && $(field "$s" status) == active ]] || continue
    active+="$s "
    start "$s" && nudge "$s"
  done < <(git ls-tree --name-only "origin/$BASE" interns/directions/)
  for s in $(tmux ls -F '#S' 2>/dev/null); do
    [[ $active == *" $s "* ]] || { tmux kill-session -t "=$s"; log "stopped $s"; }
  done
  sleep "$CYCLE" & wait $!
done
