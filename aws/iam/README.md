# IAM role for the CloudWatch agent

The instance needs a role so the CloudWatch agent can publish GPU metrics. The instance profile is the wrapper EC2 attaches to the instance.

```bash
aws iam create-role \
  --role-name llm-inference-lab-cw \
  --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'

aws iam attach-role-policy \
  --role-name llm-inference-lab-cw \
  --policy-arn arn:aws:iam::aws:policy/CloudWatchAgentServerPolicy

aws iam create-instance-profile --instance-profile-name llm-inference-lab-cw
aws iam add-role-to-instance-profile \
  --instance-profile-name llm-inference-lab-cw \
  --role-name llm-inference-lab-cw
```

Delete the role and profile after the lab. The cleanup commands are in `docs/cleanup.md`.
