#!/usr/bin/env bash
set -euo pipefail

# Launch one g4dn.xlarge for the T4 lab.
# Required environment:
#   KEY_NAME, SG_ID, INSTANCE_PROFILE
# Optional:
#   AWS_REGION (default us-east-1)

export AWS_REGION="${AWS_REGION:-us-east-1}"
: "${KEY_NAME:?set KEY_NAME}"
: "${SG_ID:?set SG_ID}"
: "${INSTANCE_PROFILE:?set INSTANCE_PROFILE}"

AMI_ID=$(aws ec2 describe-images \
  --owners amazon \
  --filters "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*" "Name=state,Values=available" \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' \
  --output text)

INSTANCE_ID=$(aws ec2 run-instances \
  --image-id "$AMI_ID" \
  --instance-type g4dn.xlarge \
  --key-name "$KEY_NAME" \
  --security-group-ids "$SG_ID" \
  --iam-instance-profile "Name=$INSTANCE_PROFILE" \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
  --count 1 \
  --query 'Instances[0].InstanceId' \
  --output text)

aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
INSTANCE_IP=$(aws ec2 describe-instances \
  --instance-ids "$INSTANCE_ID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' \
  --output text)

printf 'INSTANCE_ID=%s\nINSTANCE_IP=%s\nAMI_ID=%s\n' "$INSTANCE_ID" "$INSTANCE_IP" "$AMI_ID"
