# Cleanup

Run these only for the lab resources. Replace the placeholders first.

```bash
aws ec2 terminate-instances --instance-ids "$INSTANCE_ID"
aws ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
aws ec2 delete-security-group --group-id "$SG_ID"
aws ec2 delete-key-pair --key-name llm-inference-lab
aws iam remove-role-from-instance-profile --instance-profile-name llm-inference-lab-cw --role-name llm-inference-lab-cw
aws iam delete-instance-profile --instance-profile-name llm-inference-lab-cw
aws iam detach-role-policy --role-name llm-inference-lab-cw --policy-arn arn:aws:iam::aws:policy/CloudWatchAgentServerPolicy
aws iam delete-role --role-name llm-inference-lab-cw
aws cloudwatch delete-alarms --alarm-names llm-inference-lab-billing
```

Then confirm:

```bash
aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].InstanceId' --output json
aws ec2 describe-volumes --query 'Volumes[].VolumeId' --output json
```

Both commands should return `[]`.
