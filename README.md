# AWS LLM inference lab

This folder holds the files needed to reproduce the article lab.

## What was measured

- Local MLX run on a Mac mini with Apple M6
- One `g4dn.xlarge` T4 in `us-east-1`
- FP16 Llama 3.1 8B failed with CUDA out of memory
- AWQ INT4 Llama 3.1 8B served on the same T4
- A later T4 rerun repeated the FP16 failure and measured streaming latency
- One Spot `p5.4xlarge` H100 in `eu-north-1`
- One Spot `p5en.48xlarge` H200 node in `us-east-1`, with eight GPUs and tensor parallel size 8

`p5.4xlarge` and `p5en.48xlarge` are not available in every region. Check the offering and the capacity before launch.

## Files

- `scripts/chat.json` local request body
- `scripts/chat-aws.json` T4 request body
- `scripts/token_timer.py` one-request wall-time timer
- `scripts/stream_bench.py` streaming latency and throughput benchmark
- `scripts/gpu-bench.py` local loader versus GPU timer
- `cloudwatch/cwagent.json` NVIDIA metric collection
- `cloudwatch/dashboard.json` dashboard body
- `aws/iam/README.md` instance role and profile
- `aws/t4/launch.sh` one-instance launch
- `docs/setup.md` prerequisites
- `docs/troubleshooting.md` FP16 OOM, SSH, metrics, and curl
- `docs/cleanup.md` teardown commands
- `benchmarks/results/` measured notes and the FP16 crash log
- `article-draft.md` the article draft
- `screenshots/article/` the article screenshots

## T4 order

1. Create the billing alarm.
2. Create the key pair and an IP-restricted security group.
3. Create the CloudWatch instance role and profile.
4. Launch one `g4dn.xlarge`.
5. Install and start the CloudWatch agent.
6. Try FP16, then serve AWQ.
7. Send the chat request and run the token timer.
8. Read the CloudWatch metric tables.
9. Terminate the instance and delete the lab resources.

Replace `<your-key.pem>`, `<instance-ip>`, and `<instance-id>` with your own values.

## H100 and H200

A `p5.4xlarge` is one H100. A `p5en.48xlarge` is eight H200 GPUs. Those types are not available in every region. The measured H100 ran in `eu-north-1`. The measured H200 ran in `us-east-1`. The H200 servers used `--tensor-parallel-size 8`. Terminate each instance as soon as its measurements are saved.
