# Sourced by every script in interns/bin. Finds the main checkout and loads
# interns/ri.conf, then interns/ri.local.conf (per cluster, gitignored).

RI_BIN=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MAIN=$(cd "$RI_BIN/../.." && cd "$(git rev-parse --git-common-dir)/.." && pwd)

set -a
. "$MAIN/interns/ri.conf"
[[ -f "$MAIN/interns/ri.local.conf" ]] && . "$MAIN/interns/ri.local.conf"
set +a

# Per-cluster keys; ri.local.conf may set them. LEAD_CLUSTER is set by the
# first interns/bin/host of the project.
: "${CLUSTER:=$(scontrol show config 2>/dev/null | awk '$1 == "ClusterName" {print $3}')}"
: "${LEAD_CLUSTER:=}" "${SCRATCH:=}"
: "${HOST_PARTITION:=}" "${HOST_TIME:=}" "${HOST_CPUS:=2}" "${HOST_MEM:=8G}"

WT="$MAIN/.wt"                      # one worktree per direction: .wt/<direction>
HOSTFILE="$HOME/.ri/$NAME.host"     # node running this project's host job

die() { echo "$*" >&2; exit 1; }

# Each project's agents live on their own tmux server, named $NAME, in one
# session per direction (<direction>) plus `lead`.
tmux() { command tmux -L "$NAME" "$@"; }

# Queue a host job (host.sbatch) that starts once the given jobs (a:b:...) end.
host_job() {
  sbatch --parsable -J "$NAME-host" -D "$MAIN" -o "$WT/$NAME-host-%j.out" \
    -p "$HOST_PARTITION" -t "$HOST_TIME" -c "$HOST_CPUS" --mem="$HOST_MEM" \
    ${1:+--dependency=afterany:$1} "$RI_BIN/host.sbatch"
}

# Minutes in a Slurm time string (D-HH[:MM[:SS]], HH:MM:SS, MM[:SS]); 999999
# for anything else, such as infinite.
minutes() {
  [[ $1 =~ ^(([0-9]+)-)?([0-9]+)(:([0-9]+))?(:([0-9]+))?$ ]] || { echo 999999; return; }
  local d=${BASH_REMATCH[2]:-0} a=${BASH_REMATCH[3]} b=${BASH_REMATCH[5]:-0}
  if   [[ -n ${BASH_REMATCH[1]} ]]; then echo $(( 10#$d*1440 + 10#$a*60 + 10#$b ))
  elif [[ -n ${BASH_REMATCH[7]} ]]; then echo $(( 10#$a*60 + 10#$b ))
  else echo $(( 10#$a )); fi
}

# The direction whose worktree holds the current directory, if any.
here_direction() {
  local b; b=$(git rev-parse --abbrev-ref HEAD 2>/dev/null) || return 0
  [[ $b == "$BRANCH_PREFIX"* ]] && echo "${b#"$BRANCH_PREFIX"}"
  return 0
}

# Re-run this script on the host node if we are somewhere else.
on_host() {
  local host; host=$(cat "$HOSTFILE" 2>/dev/null) || die "no $HOSTFILE; start the host with interns/bin/host"
  [[ $(hostname) == "$host" ]] && return
  local args=() a; for a in "$@"; do args+=("$(printf %q "$a")"); done
  exec ssh -qt "$host" "cd $(printf %q "$PWD") && $(printf %q "$0") ${args[*]}"
}
