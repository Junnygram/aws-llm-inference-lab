# Measured T4 lab, 20 December 2026

Identifiers from the live run are omitted here. Use your own instance ID, IP, and security group when you repeat the lab.

## Local Mac

- Machine: Mac mini, Apple M6, 12 GPU cores, 24 GB unified memory
- Generate: Paris, 47 prompt tokens, 8 generated tokens, 34.387 tok/s, peak 4.786 GB
- Local curl: Paris, prompt 47, completion 8
- Local token timer: 8 tokens, 0.357 s, 22.403 tok/s

## AWS T4

- Instance type: g4dn.xlarge, On-Demand, us-east-1
- AMI used: ami-00e2a6027e7057492
- Launch: 2026-12-20 18:16:57 UTC
- Terminate requested: 2026-12-20 18:43:26 UTC
- Confirmed terminated: 2026-12-20 18:50:24 UTC
- Idle nvidia-smi: Tesla T4, driver 595.112.13, CUDA 13.2, 0/15360 MiB
- vLLM: 0.35.0, Python 3.11
- FP16: CUDA OOM, tried to allocate 1002.00 MiB, 14.56 GiB total, 423.81 MiB free, 14.15 GiB in use
- After FP16 crash: 0/15360 MiB, no running processes
- AWQ loaded: 12877/15360 MiB, VLLM::EngineCore 12874 MiB
- AWS curl: Paris, prompt 47, completion 8
- AWS token timer: 8 tokens, 0.332 s, 24.08 tok/s
- CloudWatch nvidia_smi_memory_used, second run: 0.0 MiB through 13:38 local, then 5787.0, 8197.0, 12877.0
- CloudWatch nvidia_smi_utilization_gpu: 0.0 for every 1-minute sample from 13:35 through 13:41 local
- Price List: $0.526 per On-Demand Linux g4dn.xlarge hour
- Compute estimate: 2007 s = 0.5575 h * $0.526 = about $0.29
- After teardown: no running or stopped instances, no volumes, lab key pair, security group, role, instance profile, or billing alarm

## Not measured

- Time to first token
- Inter-token latency
- Concurrent requests
- Sustained throughput
- Cost per million generated tokens
- H100
- H200
- Two-T4 split
- CloudWatch console dashboard
- Invoice line for this lab
