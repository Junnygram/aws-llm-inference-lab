# Setup

## Local

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install mlx-lm
```

The measured Mac run used Python 3.12.15 and mlx-lm 0.32.2.

## AWS

Confirm the account, then check quotas:

```bash
aws sts get-caller-identity
aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA
aws service-quotas get-service-quota --service-code ec2 --quota-code L-3819A6DF
aws service-quotas get-service-quota --service-code ec2 --quota-code L-417A185B
aws service-quotas get-service-quota --service-code ec2 --quota-code L-7212CCBC
```

`L-DB2E81BA` is On-Demand G and VT vCPUs. `L-3819A6DF` is Spot G and VT vCPUs. `L-417A185B` is On-Demand P instances. `L-7212CCBC` is Spot P instance requests.

The T4 walkthrough uses `us-east-1`. `p5.4xlarge` and `p5en.48xlarge` are not available in every region. Check the offering before you launch:

```bash
aws ec2 describe-instance-type-offerings \
  --region <region> \
  --location-type availability-zone \
  --filters Name=instance-type,Values=p5.4xlarge,p5en.48xlarge \
  --query 'InstanceTypeOfferings[].{Type:InstanceType,AZ:Location}' \
  --output table
```

Create the billing alarm, key pair, IP-restricted security group, and CloudWatch instance role before launch. The key pair, security group, and role have to exist in the region where the instance will run. The T4 commands are in the article and in `aws/t4/launch.sh`.

On the instance, the measured run used the Deep Learning Base OSS Nvidia Driver GPU AMI for Ubuntu 22.04, vLLM 0.35.0, and Python 3.11.
