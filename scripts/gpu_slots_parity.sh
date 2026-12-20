#!/bin/bash
set -euo pipefail
exec "$(dirname "$0")/slots-run.sh" parity
