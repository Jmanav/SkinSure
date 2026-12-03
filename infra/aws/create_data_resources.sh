#!/usr/bin/env bash
# create_data_resources.sh — Create DynamoDB tables and S3 bucket for Phase 5.
# Usage: ./create_data_resources.sh <env>
#   env: "staging" or "prod"
set -euo pipefail

ENV="${1:?Usage: $0 <env>}"
REGION="ap-south-1"

if [[ "${ENV}" != "staging" && "${ENV}" != "prod" ]]; then
    echo "Error: env must be 'staging' or 'prod', got '${ENV}'"
    exit 1
fi

SCREENINGS_TABLE="skinsure-${ENV}-screenings"
COUNTERS_TABLE="skinsure-${ENV}-counters"
HISTORY_BUCKET="skinsure-history-${ENV}-ACCOUNT_ID"

TAGS="Key=Environment,Value=${ENV} Key=Project,Value=skinsure"

echo "=== Creating Phase 5 data resources for ${ENV} ==="

# -----------------------------------------------------------------------
# 1. DynamoDB: screenings table
# -----------------------------------------------------------------------
echo ">>> Creating DynamoDB table: ${SCREENINGS_TABLE} ..."
aws dynamodb create-table \
    --table-name "${SCREENINGS_TABLE}" \
    --attribute-definitions \
        AttributeName=user_id,AttributeType=S \
        AttributeName=sk,AttributeType=S \
    --key-schema \
        AttributeName=user_id,KeyType=HASH \
        AttributeName=sk,KeyType=RANGE \
    --billing-mode PAY_PER_REQUEST \
    --tags ${TAGS} \
    --region "${REGION}" \
    --no-cli-pager

aws dynamodb wait table-exists --table-name "${SCREENINGS_TABLE}" --region "${REGION}"
echo "    ${SCREENINGS_TABLE} created."

# -----------------------------------------------------------------------
# 2. DynamoDB: counters table (with TTL)
# -----------------------------------------------------------------------
echo ">>> Creating DynamoDB table: ${COUNTERS_TABLE} ..."
aws dynamodb create-table \
    --table-name "${COUNTERS_TABLE}" \
    --attribute-definitions \
        AttributeName=pk,AttributeType=S \
    --key-schema \
        AttributeName=pk,KeyType=HASH \
    --billing-mode PAY_PER_REQUEST \
    --tags ${TAGS} \
    --region "${REGION}" \
    --no-cli-pager

aws dynamodb wait table-exists --table-name "${COUNTERS_TABLE}" --region "${REGION}"

echo ">>> Enabling TTL on ${COUNTERS_TABLE} (attribute: ttl) ..."
aws dynamodb update-time-to-live \
    --table-name "${COUNTERS_TABLE}" \
    --time-to-live-specification "Enabled=true,AttributeName=ttl" \
    --region "${REGION}" \
    --no-cli-pager
echo "    ${COUNTERS_TABLE} created with TTL enabled."

# -----------------------------------------------------------------------
# 3. S3: history bucket
# -----------------------------------------------------------------------
echo ">>> Creating S3 bucket: ${HISTORY_BUCKET} ..."
echo "    NOTE: Replace ACCOUNT_ID in the bucket name before running."
aws s3api create-bucket \
    --bucket "${HISTORY_BUCKET}" \
    --region "${REGION}" \
    --create-bucket-configuration LocationConstraint="${REGION}" \
    --no-cli-pager

aws s3api put-public-access-block \
    --bucket "${HISTORY_BUCKET}" \
    --public-access-block-configuration \
        "BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true" \
    --no-cli-pager

aws s3api put-bucket-encryption \
    --bucket "${HISTORY_BUCKET}" \
    --server-side-encryption-configuration \
        '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}' \
    --no-cli-pager

aws s3api put-bucket-versioning \
    --bucket "${HISTORY_BUCKET}" \
    --versioning-configuration Status=Enabled \
    --no-cli-pager

aws s3api put-bucket-lifecycle-configuration \
    --bucket "${HISTORY_BUCKET}" \
    --lifecycle-configuration '{
        "Rules": [{
            "ID": "expire-after-1-year",
            "Status": "Enabled",
            "Filter": {"Prefix": ""},
            "Expiration": {"Days": 365}
        }]
    }' \
    --no-cli-pager

aws s3api put-bucket-tagging \
    --bucket "${HISTORY_BUCKET}" \
    --tagging "TagSet=[{Key=Environment,Value=${ENV}},{Key=Project,Value=skinsure}]" \
    --no-cli-pager

echo "    ${HISTORY_BUCKET} created with encryption, versioning, and 365-day lifecycle."

# -----------------------------------------------------------------------
# 4. IAM statement to add to the EC2 role
# -----------------------------------------------------------------------
echo ""
echo "=== Resources created ==="
echo "  DynamoDB: ${SCREENINGS_TABLE}"
echo "  DynamoDB: ${COUNTERS_TABLE} (TTL enabled)"
echo "  S3:       ${HISTORY_BUCKET}"
echo ""
echo "=== Add this IAM statement to the skinsure-ec2 role ==="
cat <<POLICY
{
  "Sid": "Phase5DataAccess",
  "Effect": "Allow",
  "Action": [
    "dynamodb:GetItem",
    "dynamodb:PutItem",
    "dynamodb:Query",
    "dynamodb:BatchWriteItem",
    "dynamodb:DeleteItem",
    "dynamodb:UpdateItem"
  ],
  "Resource": [
    "arn:aws:dynamodb:${REGION}:ACCOUNT_ID:table/skinsure-${ENV}-screenings",
    "arn:aws:dynamodb:${REGION}:ACCOUNT_ID:table/skinsure-${ENV}-counters"
  ]
},
{
  "Sid": "Phase5HistoryBucket",
  "Effect": "Allow",
  "Action": [
    "s3:PutObject",
    "s3:GetObject",
    "s3:DeleteObject",
    "s3:ListBucket"
  ],
  "Resource": [
    "arn:aws:s3:::${HISTORY_BUCKET}",
    "arn:aws:s3:::${HISTORY_BUCKET}/*"
  ]
}
POLICY
echo ""
echo "=== Next steps ==="
echo "  1. Replace ACCOUNT_ID in the bucket name and IAM policy above"
echo "  2. Attach the IAM statement to the skinsure-ec2 role"
echo "  3. Store table/bucket names in SSM:"
echo "     aws ssm put-parameter --name /skinsure/${ENV}/SCREENINGS_TABLE --value ${SCREENINGS_TABLE} --type String"
echo "     aws ssm put-parameter --name /skinsure/${ENV}/COUNTERS_TABLE --value ${COUNTERS_TABLE} --type String"
echo "     aws ssm put-parameter --name /skinsure/${ENV}/HISTORY_BUCKET --value ${HISTORY_BUCKET} --type String"
