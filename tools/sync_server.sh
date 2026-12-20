#!/usr/bin/env bash
# Copy the Fog of War runs (v0.64.0 and up) and their ladder from the training
# server. Only copies, never deletes on either side. Safe to rerun at any time:
# finished files are skipped, partial ones continue, lost connections are retried.
#
#     tools/sync_server.sh            # host alias rbc-server from ~/.ssh/config
#     tools/sync_server.sh --check    # compare checksums afterwards, copy nothing
set -u
cd "$(dirname "$0")/.."
host=${RBC_SERVER:-rbc-server}
remote=${RBC_SERVER_REPO:-Documents/deepnash-rbc}
opts=(-rt --partial --timeout=60 --itemize-changes --stats)
[ "${1:-}" = --check ] && opts=(-rtnc --itemize-changes)

while true; do
    rsync "${opts[@]}" \
        --include='/checkpoints/' \
        --include='/checkpoints/v0.6[4-9].0/***' \
        --include='/checkpoints/v0.[7-9][0-9].0/***' \
        --include='/results/' --include='/results/tournament_fow.jsonl' \
        --exclude='*' \
        "$host:$remote/" ./
    code=$?
    case $code in
        10|12|30|35|255) echo "[sync] connection lost ($code), retrying in 30 s"; sleep 30 ;;
        *) exit $code ;;
    esac
done
