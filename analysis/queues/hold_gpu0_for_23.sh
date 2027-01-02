#!/bin/bash
# Hold GPU 0's lock (used by run_queue_23bcd.sh) until submission 23's queue is done.
cd "$(dirname "$0")/../.." || exit 1
until grep -q "queue done" analysis/queue_23.log 2>/dev/null; do sleep 60; done
rmdir analysis/.gpu0.lock
echo "[$(date '+%m-%d %H:%M:%S')] released GPU 0 lock after 23"
