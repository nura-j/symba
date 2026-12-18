#!/usr/bin/env bash
# Run the experiments in phases on two GPUs, one model per GPU at a time,
# then the analyses over all models.
#
# From the repository root, with the environment active, inside tmux:
#   bash run_all.sh all                 # every phase in order
#   bash run_all.sh baseline            # one phase
#   bash run_all.sh steering transfer   # several phases in order
#   bash run_all.sh status              # what has finished, per model and stage
#   bash run_all.sh redo phi_3 dla      # run one stage again from scratch
#   bash run_all.sh list                # the phases and their stages
#
# A phase ends with a check: if a stage of it did not finish, the script
# names the stage, its log and the command to continue, and stops. Running
# the phase again skips the stages that finished and continues the others
# with --resume.
#
# Settings (environment variables):
#   PRESET          partial or full (default partial)
#   GPU0_MODELS     models run on GPU 0, in order (default "qwen_1_7b gemma_3_4b_it")
#   GPU1_MODELS     models run on GPU 1, in order (default "phi_3 qwen2_5_3b_instruct")
#   FIXED_STEERING  1 includes the steering with fixed strengths in "all" (default 1)
#   CPU_PARALLEL    1: in "all", the representation phase runs on the CPU next
#                   to the GPU phases (default 1); 0 runs it in turn
#   CPU_THREADS     threads per process (default: number of cores / 4)
#   DRY_RUN         1 prints the commands only (default 0)
#   PY              Python interpreter (default python)

set -uo pipefail

PRESET=${PRESET:-partial}
GPU0_MODELS=${GPU0_MODELS:-"qwen_1_7b gemma_3_4b_it"}
GPU1_MODELS=${GPU1_MODELS:-"phi_3 qwen2_5_3b_instruct"}
FIXED_STEERING=${FIXED_STEERING:-1}
CPU_PARALLEL=${CPU_PARALLEL:-1}
DRY_RUN=${DRY_RUN:-0}
PY=${PY:-python}
CORES=$(nproc)
CPU_THREADS=${CPU_THREADS:-$(( CORES / 4 > 0 ? CORES / 4 : 1 ))}
ALL_MODELS="$GPU0_MODELS $GPU1_MODELS"
SELF="bash $0"

RESULTS=results
LOGS=logs/$PRESET
STATUS=$LOGS/status.tsv
MARKS=$LOGS/done

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$CPU_THREADS MKL_NUM_THREADS=$CPU_THREADS
export OPENBLAS_NUM_THREADS=$CPU_THREADS

# Phases: name, then "stage[:needed,stages][@cpu]" per stage. A stage marked
# @cpu runs without a GPU; the others run on the GPU of their model.
PHASE_ORDER="setup pairs baseline activations representation steering transfer dla pruning fixed_steering analysis summary"
declare -A PHASE=(
    [baseline]="baseline_predictions"
    [activations]="extract_activations"
    [representation]="classification:extract_activations@cpu classification_stats:classification@cpu selectivity:extract_activations@cpu explained_variance:extract_activations@cpu rank_sensitivity:extract_activations@cpu label_controls:extract_activations@cpu surface_controls@cpu"
    [steering]="relative_steering:extract_activations steering_stats:relative_steering"
    [transfer]="cross_operation:extract_activations transfer_stats:cross_operation@cpu"
    [dla]="dla"
    [pruning]="subnetwork_pruning pruning_stats:subnetwork_pruning"
    [fixed_steering]="steering:extract_activations"
)

mkdir -p "$LOGS" "$MARKS" "$LOGS/locks"
[ -f "$STATUS" ] || printf 'time\tgpu\tmodel\tstage\tstatus\texit\tseconds\n' > "$STATUS"

say() { echo "$(date '+%F %T') $*"; }

record() {  # gpu model stage status exit seconds
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date '+%F %T')" "${1:-cpu}" \
        "${2:-all}" "$3" "$4" "$5" "$6" >> "$STATUS"
}

stage_dir() {  # model stage
    local stage=$2
    [ "$stage" = coverage_report ] && stage=coverage
    if [ -n "$1" ]; then echo "$RESULTS/$PRESET/$1/$stage"
    else echo "$RESULTS/$PRESET/$stage"; fi
}

stage_status() {  # model stage -> completed, failed, started, interrupted or -
    local file
    file="$(stage_dir "$1" "$2")/run_manifest.json"
    if [ -f "$file" ]; then
        grep -o '"status": *"[a-z]*"' "$file" | head -1 | sed 's/.*"\([a-z]*\)"$/\1/'
    else echo "-"; fi
}

is_done() { [ "$(stage_status "$1" "$2")" = completed ]; }

gpu_of() {  # model -> 0 or 1
    case " $GPU0_MODELS " in *" $1 "*) echo 0 ;; *) echo 1 ;; esac
}

declare -A HELD=()
lock() {  # name: refuse to run the same work twice at the same time
    local file=$LOGS/locks/$1.lock fd
    [ -n "${HELD[$1]:-}" ] && return 0
    exec {fd}>"$file"
    if ! flock -n "$fd"; then
        echo "another run is already using '$1' ($file); wait for it to end"
        exit 1
    fi
    HELD[$1]=$fd
}

unlock() {  # name
    local fd=${HELD[$1]:-}
    [ -z "$fd" ] && return 0
    flock -u "$fd"
    exec {fd}>&-
    unset "HELD[$1]"
}

run() {  # gpu model stage [force] [stages of the same model it needs ...]
    local gpu=$1 model=$2 stage=$3 force=$4
    shift 4
    local log=$LOGS/${model:-all}/$stage.log
    local args=(--preset "$PRESET")
    if [ "$force" = force ]; then args+=(--force); else args+=(--resume); fi
    [ -n "$model" ] && args+=(--model "$model")
    if [ "$DRY_RUN" = 1 ]; then
        echo "CUDA_VISIBLE_DEVICES=$gpu $PY -m symba.scripts.$stage ${args[*]}"
        return 0
    fi
    if [ "$force" != force ] && is_done "$model" "$stage"; then
        record "$gpu" "$model" "$stage" skipped 0 0
        return 0
    fi
    local need
    for need in "$@"; do
        if ! is_done "$model" "$need"; then
            say "blocked gpu=${gpu:-cpu} ${model:-all} $stage: $need has not finished"
            record "$gpu" "$model" "$stage" "blocked:$need" - 0
            return 1
        fi
    done
    mkdir -p "$(dirname "$log")"
    say "start   gpu=${gpu:-cpu} ${model:-all} $stage"
    local start=$SECONDS
    CUDA_VISIBLE_DEVICES=$gpu "$PY" -m "symba.scripts.$stage" "${args[@]}" \
        >> "$log" 2>&1
    local code=$? seconds=$(( SECONDS - start ))
    if [ $code -eq 0 ] && is_done "$model" "$stage"; then
        say "done    gpu=${gpu:-cpu} ${model:-all} $stage (${seconds} s)"
        record "$gpu" "$model" "$stage" completed $code $seconds
        return 0
    fi
    say "FAILED  gpu=${gpu:-cpu} ${model:-all} $stage (exit $code, log $log)"
    record "$gpu" "$model" "$stage" failed $code $seconds
    return 1
}

run_spec() {  # gpu model spec
    local gpu=$1 model=$2 spec=$3 stage needs
    [[ $spec == *@cpu ]] && { gpu=""; spec=${spec%@cpu}; }
    stage=${spec%%:*}
    needs=""
    [[ $spec == *:* ]] && needs=${spec#*:}
    run "$gpu" "$model" "$stage" resume ${needs//,/ }
}

check_phase() {  # phase models...: report the stages that did not finish
    local phase=$1 m spec stage missing=0
    shift
    [ "$DRY_RUN" = 1 ] && return 0
    for m in "$@"; do
        for spec in ${PHASE[$phase]}; do
            stage=${spec%@cpu}; stage=${stage%%:*}
            if ! is_done "$m" "$stage"; then
                [ $missing = 0 ] && echo && echo "Phase '$phase' did not finish:"
                missing=1
                echo "  $m $stage: $(stage_status "$m" "$stage"); log $LOGS/$m/$stage.log"
            fi
        done
    done
    if [ $missing = 1 ]; then
        echo "Fix the cause, then continue with: $SELF $phase"
        echo "(to start a stage again from scratch: $SELF redo <model> <stage>)"
        return 1
    fi
    say "phase '$phase' finished"
}

model_phase() {  # phase: the stages of the phase for every model
    local phase=$1 m spec pids=()
    say "phase '$phase'"
    if [ "$phase" = representation ]; then
        lock representation
        for m in $ALL_MODELS; do
            ( for spec in ${PHASE[$phase]}; do run_spec "" "$m" "$spec"; done ) &
            pids+=($!)
        done
        wait "${pids[@]}"
    else
        lock gpu0
        lock gpu1
        local gpu models
        for gpu in 0 1; do
            if [ $gpu = 0 ]; then models=$GPU0_MODELS; else models=$GPU1_MODELS; fi
            ( for m in $models; do
                  for spec in ${PHASE[$phase]}; do run_spec "$gpu" "$m" "$spec"; done
              done ) &
            pids+=($!)
        done
        wait "${pids[@]}"
        unlock gpu0
        unlock gpu1
    fi
    [ "$phase" = representation ] && unlock representation
    check_phase "$phase" $ALL_MODELS
}

phase_setup() {
    say "phase 'setup'"
    [ "$DRY_RUN" = 1 ] && { echo "record the environment; download $ALL_MODELS"; return 0; }
    "$PY" -c "import symba" || { echo "symba does not import; activate the environment"; return 1; }
    local dir=$LOGS/environment
    mkdir -p "$dir"
    git rev-parse HEAD > "$dir/commit.txt" 2>&1
    git status --short > "$dir/git_status.txt" 2>&1
    nvidia-smi > "$dir/nvidia_smi.txt" 2>&1
    "$PY" --version > "$dir/python.txt" 2>&1
    "$PY" -m pip freeze > "$dir/pip_freeze.txt" 2>&1
    { echo "cores $CORES, threads per process $CPU_THREADS"; free -g; df -h .; } \
        > "$dir/machine.txt" 2>&1
    { echo "PRESET=$PRESET"; echo "GPU0_MODELS=$GPU0_MODELS"
      echo "GPU1_MODELS=$GPU1_MODELS"; } > "$dir/settings.txt"
    # Gemma needs a Hugging Face login with its terms accepted (hf auth login).
    say "downloading the weights of $ALL_MODELS"
    if ! "$PY" - $ALL_MODELS > "$dir/model_revisions.txt" 2> "$LOGS/download.log" <<'EOF'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
from symba.core.constants import MODELS
for key in sys.argv[1:]:
    path = snapshot_download(MODELS[key],
                             ignore_patterns=["*.gguf", "*.pth", "original/*"])
    print(key, MODELS[key], Path(path).name, flush=True)
EOF
    then
        echo "download failed, see $LOGS/download.log; then run: $SELF setup"
        return 1
    fi
    touch "$MARKS/setup"
    say "phase 'setup' finished (revisions in $dir/model_revisions.txt)"
}

phase_pairs() {
    say "phase 'pairs'"
    if [ "$DRY_RUN" = 1 ]; then
        echo "$PY -m symba.scripts.export_pairs --check-tokens"
        echo "$PY -m symba.scripts.preprocessing"
        return 0
    fi
    [ -f "$MARKS/setup" ] || { echo "run '$SELF setup' first"; return 1; }
    "$PY" -m symba.scripts.export_pairs --check-tokens > "$LOGS/export_pairs.log" 2>&1 \
        || { echo "export_pairs failed, see $LOGS/export_pairs.log; then run: $SELF pairs"; return 1; }
    "$PY" -m symba.scripts.preprocessing > "$LOGS/preprocessing.log" 2>&1 \
        || { echo "preprocessing found errors, see $LOGS/preprocessing.log; then run: $SELF pairs"; return 1; }
    touch "$MARKS/pairs"
    say "phase 'pairs' finished"
}

phase_analysis() {
    say "phase 'analysis'"
    lock analysis
    local m ready=1 failed=0
    for m in $ALL_MODELS; do
        [ "$DRY_RUN" = 1 ] || is_done "$m" transfer_stats || ready=0
    done
    if [ $ready = 1 ]; then
        run "" "" transfer_holm resume || failed=1
    else
        echo "transfer_holm needs transfer_stats of every model; run '$SELF transfer' first"
        failed=1
    fi
    for m in $ALL_MODELS; do run "" "$m" coverage_report resume || failed=1; done
    run "" "" paper_tables resume || failed=1
    run "" "" paper_figures resume || failed=1
    if [ $failed = 1 ] && [ "$DRY_RUN" != 1 ]; then
        echo "Phase 'analysis' did not finish; fix the cause and run: $SELF analysis"
        echo "(a stage that finished earlier is skipped; to write it again: $SELF redo all <stage>)"
        return 1
    fi
    say "phase 'analysis' finished; tables in $RESULTS/$PRESET/paper_tables, figures in $RESULTS/$PRESET/paper_figures"
}

phase_summary() {
    [ "$DRY_RUN" = 1 ] && return 0
    show_status > "$LOGS/summary.txt"
    "$PY" - "$RESULTS/$PRESET" $ALL_MODELS >> "$LOGS/summary.txt" <<'EOF'
import json, sys
from pathlib import Path
root, models = Path(sys.argv[1]), sys.argv[2:]
print("\nBaseline accuracy (clean / corrupted)")
for model in models:
    path = root / model / "baseline_predictions" / "baseline_predictions.json"
    if not path.exists():
        print(f"  {model}: no results")
        continue
    for op, r in json.loads(path.read_text())["operations"].items():
        print(f"  {model:22} {op:16} {r['clean_accuracy']:.3f} / "
              f"{r['corrupted_accuracy']:.3f}  (n={r['n']})")
EOF
    cat "$LOGS/summary.txt"
}

show_status() {
    local m phase spec stage
    echo "Preset $PRESET"
    printf '  %-9s %s\n' setup "$([ -f "$MARKS/setup" ] && echo completed || echo -)"
    printf '  %-9s %s\n' pairs "$([ -f "$MARKS/pairs" ] && echo completed || echo -)"
    printf '\n  %-15s %-22s' phase stage
    for m in $ALL_MODELS; do printf ' %-20s' "$m"; done
    echo
    for phase in baseline activations representation steering transfer dla pruning fixed_steering; do
        for spec in ${PHASE[$phase]}; do
            stage=${spec%@cpu}; stage=${stage%%:*}
            printf '  %-15s %-22s' "$phase" "$stage"
            for m in $ALL_MODELS; do printf ' %-20s' "$(stage_status "$m" "$stage")"; done
            echo
        done
    done
    printf '  %-15s %-22s' analysis coverage_report
    for m in $ALL_MODELS; do printf ' %-20s' "$(stage_status "$m" coverage_report)"; done
    echo
    for stage in transfer_holm paper_tables paper_figures; do
        printf '  %-15s %-22s %s\n' analysis "$stage" "$(stage_status "" "$stage")"
    done
}

redo() {  # model stage: run one stage again with --force
    local model=$1 stage=$2 gpu=""
    [ "$model" = all ] && model=""
    case "$stage" in
        baseline_predictions|extract_activations|relative_steering|steering_stats|cross_operation|dla|subnetwork_pruning|pruning_stats|steering)
            gpu=$(gpu_of "$model"); lock "gpu$gpu" ;;
    esac
    [ -f "$MARKS/setup" ] && export HF_HUB_OFFLINE=1
    run "$gpu" "$model" "$stage" force
}

run_phase() {
    local phase=$1
    case "$phase" in
        setup) phase_setup ;;
        pairs) phase_pairs ;;
        analysis) phase_analysis ;;
        summary) phase_summary ;;
        baseline|activations|representation|steering|transfer|dla|pruning|fixed_steering)
            if [ "$DRY_RUN" != 1 ] && [ ! -f "$MARKS/pairs" ]; then
                echo "run '$SELF setup pairs' first"; return 1
            fi
            model_phase "$phase" ;;
        *) echo "unknown phase '$phase'; phases: $PHASE_ORDER"; return 1 ;;
    esac
}

run_all() {
    local phase cpu_pid=""
    for phase in setup pairs; do  # done once; run them by name to redo them
        [ -f "$MARKS/$phase" ] && [ "$DRY_RUN" != 1 ] && continue
        run_phase "$phase" || exit 1
    done
    for phase in baseline activations; do
        run_phase "$phase" || exit 1
    done
    if [ "$CPU_PARALLEL" = 1 ]; then
        say "the representation phase runs on the CPU next to the GPU phases (log $LOGS/representation_phase.log)"
        ( run_phase representation ) > "$LOGS/representation_phase.log" 2>&1 &
        cpu_pid=$!
    else
        run_phase representation || exit 1
    fi
    local gpu_phases="steering transfer dla pruning"
    [ "$FIXED_STEERING" = 1 ] && gpu_phases="$gpu_phases fixed_steering"
    for phase in $gpu_phases; do
        if ! run_phase "$phase"; then
            [ -n "$cpu_pid" ] && echo "The representation phase goes on in the background; see $LOGS/representation_phase.log"
            exit 1
        fi
    done
    if [ -n "$cpu_pid" ]; then
        say "waiting for the representation phase"
        wait "$cpu_pid"
        # it may also be running from an earlier start of this script
        flock "$LOGS/locks/representation.lock" true
        if ! check_phase representation $ALL_MODELS; then
            echo "Its log: $LOGS/representation_phase.log"
            exit 1
        fi
    fi
    run_phase analysis || exit 1
    run_phase summary
}

[ -f "$MARKS/setup" ] && [ "$DRY_RUN" != 1 ] && export HF_HUB_OFFLINE=1

case "${1:-}" in
    ""|-h|--help) sed -n '2,/^$/p' "$0" | sed '/^$/d; s/^# \{0,1\}//'; exit 0 ;;
    all) run_all ;;
    status) show_status ;;
    list)
        echo "setup: record the environment, download the weights"
        echo "pairs: export_pairs --check-tokens, preprocessing"
        for p in baseline activations representation steering transfer dla pruning fixed_steering; do
            echo "$p: ${PHASE[$p]}"
        done
        echo "analysis: transfer_holm, coverage_report per model, paper_tables, paper_figures"
        echo "summary: status and baseline accuracy in $LOGS/summary.txt" ;;
    redo)
        [ $# -eq 3 ] || { echo "usage: $SELF redo <model|all> <stage>"; exit 1; }
        redo "$2" "$3" ;;
    *)
        for phase in "$@"; do run_phase "$phase" || exit 1; done ;;
esac
