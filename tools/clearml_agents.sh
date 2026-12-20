#!/usr/bin/env bash
# Set up and start the clearml-agent workers on the training server:
#   gpu queue: training runs (scripts/clearml_run.py), on GPU 0
#   cpu queue: ladder runs (scripts/clearml_ladder.py), CPU only
#
#     tools/clearml_agents.sh setup     # once: install the agent, add its config
#     tools/clearml_agents.sh start     # start both workers (detached)
#     tools/clearml_agents.sh stop      # stop them
#     tools/clearml_agents.sh status
#
# Needs ~/clearml.conf with the server and keys first: run `clearml-init` and
# paste the credentials made under Settings > Workspace in the web UI. The agent
# clones the repository over SSH, so this machine's SSH key must be able to
# read it on GitHub.
set -euo pipefail
GPU=${CLEARML_GPU:-0}
CONF=${CLEARML_CONFIG_FILE:-$HOME/clearml.conf}
host=$(hostname -s)

need_conf() {
    [ -f "$CONF" ] || { echo "no $CONF: run clearml-init first"; exit 1; }
}

case "${1:-}" in
setup)
    need_conf
    command -v uv >/dev/null || { echo "uv is not installed"; exit 1; }
    uv tool install --upgrade clearml-agent
    if grep -q "^agent *{" "$CONF"; then
        echo "$CONF already has an agent section; add these keys to it by hand:"
    else
        echo "adding an agent section to $CONF:"
    fi
    block=$(cat <<'EOF'
agent {
    # install from the repository's uv.lock (uv sync --locked) with the clearml extra
    package_manager {
        type: uv
        uv_sync_extra_args: ["--extra", "clearml"]
        uv_run_extra_args: ["--extra", "clearml"]
    }
    # clone over SSH with this machine's key
    force_git_ssh_protocol: true
}
sdk {
    storage {
        cache {
            # ladder runs download many checkpoints; keep them cached
            default_cache_manager_size: 2000
        }
    }
}
EOF
)
    echo "$block"
    grep -q "^agent *{" "$CONF" || printf '\n%s\n' "$block" >> "$CONF"
    ;;
start)
    need_conf
    CLEARML_WORKER_ID="$host:gpu$GPU" clearml-agent daemon \
        --queue gpu --gpus "$GPU" --create-queue --detached
    CLEARML_WORKER_ID="$host:cpu" clearml-agent daemon \
        --queue cpu --cpu-only --create-queue --detached
    ;;
stop)
    CLEARML_WORKER_ID="$host:gpu$GPU" clearml-agent daemon --queue gpu --gpus "$GPU" --stop || true
    CLEARML_WORKER_ID="$host:cpu" clearml-agent daemon --queue cpu --cpu-only --stop || true
    ;;
status)
    clearml-agent daemon --status || true
    ;;
*)
    sed -n '2,13p' "$0"; exit 1 ;;
esac
