#!/usr/bin/env bash
# Run experiment steps on the GPU box, from the repo root (/root/sfd). Each step logs to
# outputs/experiments/_session_logs/<step>[_partN].log and appends start/end lines to session.log.
#
#   bash scripts/session.sh smoke                 # ~5-10 min: every script, 1 scene, 2 steps
#   bash scripts/session.sh idea1 gate            # then look at the gate images before idea3a
#   bash scripts/session.sh idea3a idea3b idea2 videos
#
# Long steps run in chunks of $CHUNK new scenes (default 12), each in a fresh process, until every scene is DONE:
# host RAM grows slowly over a long run (an OOM kill at scene 39 of idea3b, 2026-11-22), and a fresh process resets it.
# Steps are resumable: re-running a step skips scenes already marked DONE.
set -uo pipefail
cd "$(dirname "$0")/.."
export SFD_SESSION_DATE=${SFD_SESSION_DATE:-$(date +%F)} PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2
export DIFFSYNTH_DOWNLOAD_SOURCE=HuggingFace DIFFSYNTH_MODEL_BASE_PATH=${DIFFSYNTH_MODEL_BASE_PATH:-/root/models}
E=outputs/experiments
L=$E/_session_logs
mkdir -p "$L"
D=$SFD_SESSION_DATE
CHUNK=${CHUNK:-12}

run() {
  local name=$1; shift
  echo "=== $name start $(date '+%F %T')" | tee -a "$L/session.log"
  python "$@" > "$L/$name.log" 2>&1
  local rc=$?
  echo "=== $name end rc=$rc $(date '+%F %T')" | tee -a "$L/session.log"
  [ $rc -ne 0 ] && tail -20 "$L/$name.log"
  return $rc
}

# chunked NAME EXPDIR script.py [args...]: repeat in fresh processes until status.json says done == total.
chunked() {
  local name=$1 expdir=$2; shift 2
  local prev=-1 i st n tot
  for i in $(seq 1 20); do
    run "${name}_part$i" "$@" --max_new_scenes "$CHUNK"
    st=$(python -c "import json; d=json.load(open('$expdir/status.json')); print(d['done'], d['total'])" 2>/dev/null || echo "0 1")
    n=${st% *}; tot=${st#* }
    echo "=== $name progress $n/$tot" | tee -a "$L/session.log"
    [ "$n" -ge "$tot" ] && return 0
    [ "$n" -eq "$prev" ] && { echo "=== $name STOPPED: no progress" | tee -a "$L/session.log"; return 1; }
    prev=$n
  done
}
viewer() { for d in "$E/${D}_$1"*; do [ -f "$d/results.csv" ] && python scripts/make_viewer.py "$d"; done; }

for step in "$@"; do
  case $step in
    smoke)
      run smoke_idea1 scripts/run_multi_object.py --smoke
      run smoke_idea3a scripts/run_hires2k.py --smoke
      run smoke_idea3b scripts/run_single_pass.py --smoke
      run smoke_idea2 scripts/run_pareto.py --smoke
      run smoke_videos scripts/make_videos.py --kind idea3b --exp_dir "$E/${D}_idea3b_single_pass_smoke" --ids 200 --smoke
      viewer idea1_multi_object_smoke; viewer idea2_pareto_smoke
      [ -d "$E/${D}_idea2_pareto_smoke" ] && python scripts/make_curves.py "$E/${D}_idea2_pareto_smoke"
      grep -h "rc=" "$L/session.log" | tail -5 ;;
    idea1)      chunked idea1 "$E/${D}_idea1_multi_object" scripts/run_multi_object.py; viewer idea1_multi_object ;;
    idea1_t095) chunked idea1_t095 "$E/${D}_idea1_multi_object_t095" scripts/run_multi_object.py --t_switch 0.95; viewer idea1_multi_object_t095 ;;
    gate)       run gate scripts/run_hires2k.py --gate; viewer idea3a_hires2k_gate ;;
    idea3a)     chunked idea3a "$E/${D}_idea3a_hires2k" scripts/run_hires2k.py; viewer idea3a_hires2k ;;
    idea3b)     chunked idea3b "$E/${D}_idea3b_single_pass" scripts/run_single_pass.py; viewer idea3b_single_pass ;;
    idea2)      chunked idea2 "$E/${D}_idea2_pareto" scripts/run_pareto.py; viewer idea2_pareto
                python scripts/make_curves.py "$E/${D}_idea2_pareto" ;;
    idea2_extra) chunked idea2_extra "$E/${D}_idea2_pareto_extra" scripts/run_pareto.py --only full_hr_5 full_hr_7 --tag extra
                 python scripts/make_curves.py "$E/${D}_idea2_pareto" "$E/${D}_idea2_pareto_extra" ;;
    videos)
      run videos_idea1 scripts/make_videos.py --kind idea1 --exp_dir "$E/${D}_idea1_multi_object_t095" --ids 200 202 209 214 219 221
      run videos_idea3b scripts/make_videos.py --kind idea3b --exp_dir "$E/${D}_idea3b_single_pass" --ids 200 214 0 7 ;;
    *) echo "unknown step: $step" ;;
  esac
done
