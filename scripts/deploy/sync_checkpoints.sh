#!/usr/bin/env bash
# sync_checkpoints.sh — Download model checkpoints from S3.
#
# Usage:
#   CHECKPOINTS_S3_URI=s3://skinsure-models-<name>/checkpoints/ bash scripts/deploy/sync_checkpoints.sh
#
# Requires: AWS CLI v2 with read access to the bucket.
set -euo pipefail

if [[ -z "${CHECKPOINTS_S3_URI:-}" ]]; then
    echo "Error: CHECKPOINTS_S3_URI is not set."
    echo "Usage: CHECKPOINTS_S3_URI=s3://skinsure-models-<name>/checkpoints/ $0"
    exit 1
fi

echo "Syncing checkpoints from ${CHECKPOINTS_S3_URI} ..."
aws s3 sync "${CHECKPOINTS_S3_URI}" models/checkpoints/ --exclude "*" --include "*.pth"

EXPECTED=(
    "models/checkpoints/efficientNet/efficientnet_b1_5cls_skin_v2.pth"
    "models/checkpoints/convNext/convnext_tiny_5cls_skin_v2.pth"
    "models/checkpoints/swin/swin_tiny_5cls_skin_v2.pth"
)
MISSING=0
for f in "${EXPECTED[@]}"; do
    if [[ -f "$f" ]]; then
        echo "  OK $f ($(du -h "$f" | cut -f1))"
    else
        echo "  MISSING: $f"
        MISSING=1
    fi
done

if [[ $MISSING -eq 1 ]]; then
    echo "Error: One or more checkpoints missing after sync."
    exit 1
fi
echo "All checkpoints present."
