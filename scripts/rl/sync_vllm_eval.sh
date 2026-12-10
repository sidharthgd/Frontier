#!/bin/zsh
# Copy the real-vLLM eval results (~/runs on the A100 node) and its log to
# rl_runs/chameleon/vllm_eval/ every 15 minutes. Run from the Frontier repo root:
#   nohup zsh scripts/rl/sync_vllm_eval.sh > rl_runs/chameleon/vllm_eval_sync.log 2>&1 &
# Stop it with: pkill -f sync_vllm_eval.sh
cd "$(dirname "$0")/../.."
HOST=${CHAMELEON_HOST:-cc@192.5.86.155}
INTERVAL=${SYNC_INTERVAL:-900}
mkdir -p rl_runs/chameleon/vllm_eval
while true; do
    if rsync -az --timeout=120 "$HOST":~/runs/ rl_runs/chameleon/vllm_eval/ \
        && rsync -az --timeout=120 "$HOST":run_eval.log rl_runs/chameleon/vllm_eval/; then
        echo "synced $(date)"
    else
        echo "sync FAILED $(date)"
    fi
    sleep $INTERVAL
done
