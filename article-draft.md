# How to Run LLM Inference on AWS GPUs: A Hands-On Guide to T4, H100, and H200 with vLLM

An 8B model in FP16 is about 16 GB of weights. A Tesla T4 is sold as a 16 GB GPU. Those two numbers look like a match. They are not. The weights have to share the card with the KV cache, the CUDA workspace, and the serving engine. This lab loads Llama 3.1 8B on one `g4dn.xlarge`, watches the FP16 load die with `CUDA out of memory`, then serves an AWQ 4-bit build of the same model on the same card. The same 8B models were then served on one H100 and on eight H200 GPUs.

The hands-on work is the T4 run, a local Mac run, the H100 Spot runs, and the eight-GPU H200 Spot runs. Later H100 and H200 instances filled the missing loaded-memory and sustained measurements. You will check the GPU quota, watch the T4 FP16 load fail, serve the models that fit, send the same chat request, measure streaming latency and throughput, read CloudWatch, and delete the instances.

The path is short on purpose. The Mac answers first. The T4 then shows the memory failure and the cheaper fit. The H100 shows the same 8B model in FP16 on one 80 GB card. The H200 run uses tensor parallelism across eight GPUs. A `p5.4xlarge` is one H100. A `p5en.48xlarge` is eight H200 GPUs, not one. Those two shapes are not a single-GPU comparison. `p5.4xlarge` and `p5en.48xlarge` are not available in every AWS region. On-Demand launches of both P instances failed with insufficient capacity, so the measured H100 and H200 runs are Spot.

## What was actually run

| Experiment | Hardware | Result |
| --- | --- | --- |
| Local Llama 3.1 8B 4-bit | Mac mini, Apple M6, 12 GPU cores, 24 GB unified memory | Answered. Peak memory `4.786 GB`. |
| FP16 Llama 3.1 8B on one T4 | `g4dn.xlarge`, `us-east-1` | Did not start. CUDA out of memory. |
| AWQ INT4 Llama 3.1 8B on the same T4 | same instance | Started. `12877 / 15360 MiB`. One short request returned Paris. |
| Two-T4 split | second `g4dn.xlarge` | Not launched. The quantized model already fit. |
| H100 FP16 and AWQ | Spot `p5.4xlarge`, `eu-north-1c` | Both served. The later FP16 `nvidia-smi` showed `77877 / 81559 MiB`. The earlier AWQ run showed `77935 / 81559 MiB`. |
| H200 8B FP16 and AWQ, plus 70B FP16 and AWQ | Spot `p5en.48xlarge`, `us-east-1b`, tensor parallel size 8 | All four servers answered Paris. The later 70B FP16 run showed `139677 / 143771 MiB` on each GPU. |

The lab reports three different rates. The local `mlx_lm.generate` line prints prefill and decode tokens per second from the MLX runtime. `scripts/token_timer.py` divides the server's `completion_tokens` by the full request wall time. That wall time includes HTTP and prefill, and the request stays unstreamed. `scripts/stream_bench.py` counts server-sent content chunks and divides that count by wall time. The script prints the result as `tokens_per_second`. That printed name is a chunk rate. One stream request used `max_tokens` 128. The concurrency run used 4 requests at concurrency 4. The sustained run used 8 requests at concurrency 2 and `max_tokens` 64. These are short lab measurements. A production capacity test needs a longer run.

The curl, timer, and stream commands ran on this Mac. The client was a Mac in the Toronto area. No ping or traceroute was saved during the T4, H100, or H200 runs, so a time-to-first-token number still includes the network path from that client to the instance.

The T4 walkthrough screenshots, the T4 CloudWatch tables, and the T4 stream numbers in section 11 are from the same 22 December run. The H100 FP16 loaded `nvidia-smi` is from a later H100 instance. The H100 stream numbers stay with the earlier H100 run, and the text says so. The 70B FP16 row is the later H200 run, including the sustained measurement.

## What you need

- An AWS account with the AWS CLI configured
- A region that offers the instance type you plan to launch. `p5.4xlarge` and `p5en.48xlarge` are not available in every region.
- On-Demand G quota of at least 4 vCPUs for one `g4dn.xlarge`
- For the H100 or H200 path, On-Demand P quota and Spot P quota large enough for that instance
- A key pair, and your current public IP
- An Apple Silicon Mac and Python 3.12 if you want the local half

The T4 walkthrough uses `us-east-1`. Check the region offering and the capacity before you launch an H100 or H200 instance. A region can offer the type and still have no spare capacity.

The commands below use placeholders. The T4 walkthrough screenshots are from the 22 December T4 run. The H100 FP16 memory screenshot and the 70B FP16 screenshots are from the later H100 and H200 instances. The console dashboard screenshots are from the earlier measured runs. Replace the placeholders when you run the lab.

## 1. Why the model does not fit

Download Llama 3.1 8B and what lands on disk is a set of large files. Those files are **weights**: about 8 billion numbers. Training finds the weights. After training they stay frozen. **Inference** uses those frozen weights to turn a prompt into the next token, then the next, until the answer is done.

The file size is arithmetic:

```
file size ≈ number of weights × bytes per weight
```

| Model | Weights | Size at 2 bytes per weight |
| --- | ---: | ---: |
| Llama 3.1 8B | about 8 billion | about 16 GB |
| Llama 3.1 70B | about 70 billion | about 140 GB |

Keep that formula. A 16 GB weight file does not leave room for the rest of the serving process on a 16 GB card. A 140 GB weight file does not fit on one T4, and it does not fit on one 80 GB H100 either.

**Training** and **inference** use the same kind of chip for different jobs. Training reads a dataset, measures error, and writes new weights. Inference answers a live request. The user is waiting, so latency and the cost of an idle GPU matter more than raw training throughput.

Inference uses frozen weights to turn a prompt into tokens. **Prefill** reads the prompt and builds the KV cache. **Decode** writes one new token at a time and reads that cache again. A long prompt makes prefill expensive. Decode is usually limited by how fast the GPU can read weights and cache from memory. An HTTP duration that only shows the whole request hides which of those two phases was slow.

GPU memory has more than one tenant:

1. **Weights.** Llama 3.1 8B at 2 bytes per weight is about 16 GB, or about 14.9 GiB. NVIDIA and AWS quote GPU memory in GB on product pages and GiB in several EC2 tables. This lab uses the `nvidia-smi` figure, `15360 MiB`.
2. **KV cache.** The cache stores keys and values so the next token does not recompute the whole prompt. It grows with sequence length and with the number of concurrent requests.
3. **Runtime memory.** Activations, CUDA graphs, and the vLLM server itself need room after the weights land.

For Llama 3.1 8B the KV cache estimate used here is:

```
2 (key and value) × 32 layers × 8 KV heads × 128 dimensions × 2 bytes
= 131,072 bytes per token
= 128 KiB per token
```

That assumes FP16 KV cache, grouped-query attention with 8 KV heads, and one sequence. A 4,096-token context is then about 512 MiB for one request. Eight concurrent 4,096-token requests would want about 4 GiB, before fragmentation. vLLM also reserves cache up front for `--max-model-len`, so a short answer can still fail if the configured context is large.

FP16 and BF16 both store a weight in 2 bytes. The T4 is compute capability 7.5. Its tensor cores support FP16. Native BF16 tensor-core math starts at compute capability 8.0, so vLLM casts BF16 weights to FP16 while loading. The size stays about 16 GB. AWQ stores most weights in 4 bits and keeps a small set of values in higher precision. That is why the same 8B model can miss on FP16 and fit as AWQ.

GPU compute utilization and GPU memory utilization are different signals. A card can be almost full of weights and still show 0 percent compute utilization while it waits for the next request. The hourly bill does not care which of those two numbers is low.

A production server is larger than one `vllm serve` process. A common open stack has a router, a serving engine such as vLLM, and a cache manager. The router matters because a GPU worker is not a stateless web server. If a conversation's KV cache already sits on one engine, sending the next turn to a different engine forces another prefill. The cache manager matters because GPU memory runs out. Some systems spill KV cache to CPU RAM or NVMe. That spill is slower than keeping the cache on the GPU.

Batch size changes the meaning of tokens per second. One request on a whole GPU can look fast to that one user and still leave the GPU poorly used. Production serving puts several requests into one forward pass, then tries to keep each user above a usable speed. This lab measures batch size 1, concurrency 4, and a short sustained run. Those are lab points, not a production capacity claim.

Cold start is part of the same operations problem. Stopping one model and loading another means reading the weights again, allocating KV cache, and warming the engine. A larger weight file makes that wait longer. Autoscaling a GPU node is slower than autoscaling a small web process for that reason.

## 2. The AWS nodes this article talks about

Keep the catalogue short. The lab node is the T4. The production nodes are named so the T4 result has somewhere to go.

| Instance | GPUs | GPU memory | Role here |
| --- | --- | --- | --- |
| `g4dn.xlarge` | 1 × T4 | 16 GiB | Launched On-Demand in `us-east-1` |
| `g5.xlarge` | 1 × A10G | 22 GiB | Next G-family step if a T4 is too small |
| `g6.xlarge` | 1 × L4 | 22 GiB | Newer G-family inference node |
| `g6e.xlarge` | 1 × L40S | 44 GiB | Larger single-GPU inference node |
| `p5.4xlarge` | 1 × H100 | 80 GiB | One-H100 node. Launched as Spot in `eu-north-1c` |
| `p5.48xlarge` | 8 × H100 | 640 GiB | Eight-H100 node with NVSwitch. Not launched |
| `p5en.48xlarge` | 8 × H200 | 1,128 GiB | Eight-H200 node. Launched as Spot in `us-east-1b`. Not a single-GPU comparison |

H100 and H200 are both Hopper-generation data-center GPUs. The H200 keeps the same compute generation and raises memory from 80 GB to 141 GB. NVIDIA lists T4 memory bandwidth at 320 GB/s, H100 SXM bandwidth at 3.35 TB/s, and H200 bandwidth at 4.8 TB/s. AWS lists `p5.4xlarge` as one H100 with 80 GB of HBM3. The extra H200 memory is what lets a larger weight file, or a larger KV cache, stay on the card. An eight-GPU H200 instance is a different machine from one H100. Compare them only after naming the GPU count, the parallel mode, and the model.

| | T4 | H100 | H200 |
| --- | --- | --- | --- |
| GPU memory in this lab | `15360 MiB` | `81559 MiB` | `143771 MiB` per GPU |
| Memory bandwidth, NVIDIA list | 320 GB/s | 3.35 TB/s | 4.8 TB/s |
| AWS shape used here | `g4dn.xlarge`, 1 GPU | `p5.4xlarge`, 1 GPU | `p5en.48xlarge`, 8 GPUs |
| 8B FP16 in this lab | did not start | served | served with tensor parallel size 8 |
| 70B in this lab | not attempted | not attempted | served as FP16 and as AWQ |

Choose the node in this order. First ask whether the model plus KV cache fits on one GPU of that type. If it does not, try quantization, a shorter context, or a smaller model. If it still does not fit, move to a larger GPU. Split across GPUs only after those cheaper fixes fail. If the split stays inside one eight-GPU node, tensor parallelism is the usual cut. If the split crosses two servers, the link is the network, and pipeline parallelism is usually the safer cut.

On a T4, H100, or H200, watch the same signals: GPU memory used, GPU utilization, time to first token, tokens per second, and the hourly price while the model sits loaded. CloudWatch's default EC2 metrics do not include GPU memory or GPU utilization. Something on the instance has to read the NVIDIA counters. This lab uses `nvidia-smi` and the CloudWatch agent.

Decode is often limited by how fast the GPU can read weights and the KV cache. A rough ceiling is memory bandwidth divided by the bytes read per token. For the FP16 8B weight file alone, 16 GB at the T4's 320 GB/s is about 20 tokens per second if every weight is read once and nothing else moves. That is a bandwidth ceiling, not a measured serving rate. The lab timer includes HTTP and prefill, so it is a different number.

On-Demand Linux prices checked in the AWS Price List for `us-east-1` on 20 December 2026:

| Instance | Price per hour |
| --- | ---: |
| `g4dn.xlarge` | $0.526 |
| `p5.4xlarge` | $6.88 |
| `p5en.48xlarge` | $63.296 |

Those prices change by region and over time. Check the Price List again before you launch. One idle hour on `p5en.48xlarge` costs more than the whole T4 lab. The H100 and H200 instance types are not available in every region, so the launch region is part of the plan.

## 3. Run the model locally first

I ran the local half because that is the machine I have. My spec is a Mac mini with an Apple M6, 12 GPU cores, and 24 GB of unified memory. This Mac has no CUDA, so the local runtime is MLX.

You can choose to run the same local half on your own computer if you have an Apple Silicon Mac and enough unified memory for this 4-bit Llama 3.1 8B model. On my Mac, the generate run peaked at `4.786 GB`. Local MLX numbers and AWS vLLM numbers are not a controlled comparison. Different runtime, different quantization, different memory system.

A small training script in the companion lab folder, `scripts/gpu-bench.py`, times data loading against GPU time. Use it to see whether the chip is busy or waiting on the loader. The AWS half needs the same habit: measure GPU memory, and measure GPU utilization, as two separate numbers.

The local inference environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install mlx-lm
```

This lab used Python 3.12.15 and `mlx-lm` 0.32.2.

```bash
mlx_lm.generate --model mlx-community/Llama-3.1-8B-Instruct-4bit --prompt "What is the capital of France? Answer in one sentence." --max-tokens 64 --temp 0
```

![Terminal output of mlx_lm.generate answering that the capital of France is Paris, with peak memory 4.786 GB](screenshots/article/01-local-generate.png)

*Figure. The local 4-bit model answers Paris. Prefill is 255.828 tokens per second, decode is 34.387 tokens per second, and peak memory is 4.786 GB.*

`The capital of France is Paris.` is the answer. `Prompt: 47 tokens, 255.828 tokens-per-sec` is prefill. `Generation: 8 tokens, 34.387 tokens-per-sec` is decode. `Peak memory: 4.786 GB` is the unified memory MLX held for this 4-bit model. `--max-tokens 64` is a ceiling. The model stopped at 8 tokens because the sentence was finished.

Start the local server and leave it running:

```bash
mlx_lm.server --model mlx-community/Llama-3.1-8B-Instruct-4bit --host 0.0.0.0 --port 8080
```

![MLX server listening on port 8080 after the model download completes](screenshots/article/02-local-server.png)

*Figure. The MLX server is listening on port 8080 after the model download.*

`Starting httpd at 0.0.0.0 on port 8080` means the server is accepting requests. The warning is from MLX: this server is a lab tool, not a production gateway.

`scripts/chat.json`:

```json
{
  "model": "mlx-community/Llama-3.1-8B-Instruct-4bit",
  "temperature": 0,
  "max_tokens": 64,
  "stream": false,
  "messages": [
    {
      "role": "user",
      "content": "What is the capital of France? Answer in one sentence."
    }
  ]
}
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" --data-binary @scripts/chat.json
```

![Local curl response with the Paris answer, 47 prompt tokens, and 8 completion tokens](screenshots/article/03-local-curl.png)

*Figure. The local chat completion returns Paris, with 47 prompt tokens and 8 completion tokens.*

The reply is an OpenAI-style `chat.completion`. `usage.prompt_tokens` is 47 and `usage.completion_tokens` is 8. The saved reply also records `cached_tokens: 46`, which means the server reused almost the whole prompt from the prompt cache. The screenshot line is cut at the terminal edge, so that field is only partly visible.

```bash
python scripts/token_timer.py --url http://127.0.0.1:8080/v1/chat/completions --model mlx-community/Llama-3.1-8B-Instruct-4bit --max-tokens 64
```

![Local token timer showing 8 tokens in 0.357 seconds and 22.403 tokens per second](screenshots/article/04-local-token-timer.png)

*Figure. One local request took 0.357 seconds and produced 8 tokens, or 22.403 tokens per second.*

`wall_time_s: 0.357` is the whole request, rounded to milliseconds. `tokens_per_second: 22.403` is `completion_tokens` divided by the unrounded wall time. `8 / 0.357` is `22.409`. The printed rate is `22.403` because the script divided by the unrounded wall time. That rate is lower than the generate decode line because the timer includes HTTP and prefill. The timer measures the full request. Time to first token needs a streamed request.

## 4. Prepare the AWS account

Confirm the CLI identity, then check the GPU quotas.

```bash
aws sts get-caller-identity
```

![AWS CLI caller identity for the lab account](screenshots/article/06-aws-identity.png)

*Figure. The CLI identity check for the lab account. The UserId, account ID, and ARN are covered.*

If the account is wrong, stop. The screenshot shows the lab account, with the UserId, account ID, and ARN covered.

```bash
aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --query 'Quota.{Name:QuotaName,Value:Value}' --output table
```

![On-Demand G and VT quota of 768 vCPUs](screenshots/article/06-aws-ondemand-quota.png)

*Figure. The On-Demand G and VT quota was 768 vCPUs, enough for one g4dn.xlarge.*

```bash
aws service-quotas get-service-quota --service-code ec2 --quota-code L-3819A6DF --query 'Quota.{Name:QuotaName,Value:Value}' --output table
```

![Spot G and VT quota of 0 vCPUs](screenshots/article/06-aws-spot-quota.png)

*Figure. The Spot G and VT quota was 0, so the lab used On-Demand.*

`L-DB2E81BA` is On-Demand G and VT vCPUs. This account had `768.0`, enough for one `g4dn.xlarge`. `L-3819A6DF` is the Spot G quota. It was `0.0`, so the T4 lab used On-Demand.

The H100 and H200 instances use P quotas. Check those in the region where you will launch:

```bash
aws service-quotas get-service-quota --service-code ec2 --quota-code L-417A185B --query 'Quota.{Name:QuotaName,Value:Value}' --output table
aws service-quotas get-service-quota --service-code ec2 --quota-code L-7212CCBC --query 'Quota.{Name:QuotaName,Value:Value}' --output table
```

`L-417A185B` is On-Demand P instances. `L-7212CCBC` is Spot P instance requests. This account had `768` and `384` vCPUs. A `p5.4xlarge` needs 16 vCPUs. A `p5en.48xlarge` needs 192 vCPUs. Confirm the current values in your own account.

Create a billing alarm before the launch. Billing metrics are in `us-east-1`. The alarm does not stop the instance. It only notifies you.

```bash
aws cloudwatch put-metric-alarm \
  --alarm-name llm-inference-lab-billing \
  --metric-name EstimatedCharges \
  --namespace AWS/Billing \
  --statistic Maximum \
  --period 21600 \
  --threshold 10 \
  --comparison-operator GreaterThanThreshold \
  --dimensions Name=Currency,Value=USD \
  --evaluation-periods 1 \
  --treat-missing-data notBreaching

aws cloudwatch describe-alarms --alarm-names llm-inference-lab-billing --query 'MetricAlarms[].{Name:AlarmName,Metric:MetricName,State:StateValue,Threshold:Threshold}' --output table
```

![Billing alarm llm-inference-lab-billing with threshold 10 and state INSUFFICIENT_DATA](screenshots/article/07-billing-alarm.png)

*Figure. The billing alarm exists with a threshold of 10 USD. INSUFFICIENT_DATA is normal just after creation.*

`INSUFFICIENT_DATA` is normal just after the alarm is created. AWS has not published a new estimated-charge datapoint yet.

## 5. Launch one T4

Create a key pair and keep the private key off the article.

```bash
aws ec2 create-key-pair --key-name llm-inference-lab --query KeyMaterial --output text > <your-key.pem>
chmod 400 <your-key.pem>
aws ec2 describe-key-pairs --key-names llm-inference-lab --query 'KeyPairs[].{Name:KeyName,Fingerprint:KeyFingerprint}' --output table
```

![Key pair llm-inference-lab and its fingerprint](screenshots/article/08-keypair-sg.png)

*Figure. The lab key pair name and fingerprint. The private key itself is not shown.*

Create a security group that allows SSH and the model port from your IP only.

```bash
MYIP=$(curl -s https://checkip.amazonaws.com)
SG_ID=$(aws ec2 create-security-group --group-name llm-inference-lab --description "LLM inference lab, IP-restricted" --query GroupId --output text)
aws ec2 authorize-security-group-ingress --group-id "$SG_ID" --protocol tcp --port 22 --cidr "${MYIP}/32"
aws ec2 authorize-security-group-ingress --group-id "$SG_ID" --protocol tcp --port 8000 --cidr "${MYIP}/32"
aws ec2 describe-security-groups --group-ids "$SG_ID" --query 'SecurityGroups[0].IpPermissions[].{Port:FromPort,Cidr:IpRanges[0].CidrIp}' --output table
```

![Security group allowing ports 22 and 8000 from one public IP](screenshots/article/08-security-group.png)

*Figure. Ports 22 and 8000 are limited to one public IP.*

Use your own `/32`. Do not open port 8000 to `0.0.0.0/0`.

vLLM here uses plain HTTP with no API key. Keep this setup for lab use only.

The instance needs a role so the CloudWatch agent can publish metrics. An instance profile is the wrapper EC2 attaches to the instance.

```bash
aws iam create-role --role-name llm-inference-lab-cw --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name llm-inference-lab-cw --policy-arn arn:aws:iam::aws:policy/CloudWatchAgentServerPolicy
aws iam create-instance-profile --instance-profile-name llm-inference-lab-cw
aws iam add-role-to-instance-profile --instance-profile-name llm-inference-lab-cw --role-name llm-inference-lab-cw
```

Resolve the Deep Learning AMI, then launch. This run used `ami-00e2a6027e7057492`. AMI IDs change. Use the ID your account returns.

```bash
AMI_ID=$(aws ec2 describe-images \
  --owners amazon \
  --filters "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*" "Name=state,Values=available" \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' \
  --output text)

INSTANCE_ID=$(aws ec2 run-instances \
  --image-id "$AMI_ID" \
  --instance-type g4dn.xlarge \
  --key-name llm-inference-lab \
  --security-group-ids "$SG_ID" \
  --iam-instance-profile Name=llm-inference-lab-cw \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3","DeleteOnTermination":true}}]' \
  --count 1 \
  --query 'Instances[0].InstanceId' \
  --output text)

aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
INSTANCE_IP=$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
aws ec2 describe-instances --instance-ids "$INSTANCE_ID" --query 'Reservations[].Instances[].{Id:InstanceId,Type:InstanceType,State:State.Name,PublicIp:PublicIpAddress}' --output table
```

![g4dn.xlarge in the running state with its public IP](screenshots/article/09-g4dn-running.png)

*Figure. The g4dn.xlarge is running, with its instance ID and public IP.*

The measured instance was a `g4dn.xlarge` in `running` state. Your instance ID and IP will be different.

```bash
ssh -i <your-key.pem> ubuntu@<instance-ip> nvidia-smi
```

![Idle nvidia-smi output showing one Tesla T4 with 0 MiB used of 15360 MiB](screenshots/article/10-nvidia-smi-idle.png)

*Figure. Idle T4 baseline: driver 595.112.13, CUDA 13.2, 0 MiB of 15360 MiB, and no GPU process. The key path is visible.*

This is the baseline. One Tesla T4, driver `595.112.13`, CUDA `13.2`, `0MiB / 15360MiB`, and no GPU process.

## 6. Turn on GPU metrics before the model load

Default EC2 metrics show CPU, network, and status checks. They do not show T4 memory. Install the CloudWatch agent and collect `nvidia_gpu` metrics every 60 seconds: `utilization_gpu`, `utilization_memory`, `memory_used`, `memory_total`, `temperature_gpu`, and `power_draw`.

On the instance:

```bash
cd /tmp
curl -fsSL -o amazon-cloudwatch-agent.deb https://amazoncloudwatch-agent.s3.amazonaws.com/ubuntu/amd64/latest/amazon-cloudwatch-agent.deb
sudo dpkg -i -E amazon-cloudwatch-agent.deb
```

Save this agent config as `/opt/aws/amazon-cloudwatch-agent/etc/nvidia.json`:

```json
{
  "metrics": {
    "namespace": "CWAgent",
    "append_dimensions": {
      "InstanceId": "${aws:InstanceId}"
    },
    "metrics_collected": {
      "nvidia_gpu": {
        "measurement": [
          "utilization_gpu",
          "utilization_memory",
          "memory_used",
          "memory_total",
          "temperature_gpu",
          "power_draw"
        ],
        "metrics_collection_interval": 60
      }
    }
  }
}
```

Start the agent with that config:

```bash
sudo /opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl \
  -a fetch-config -m ec2 -s \
  -c file:/opt/aws/amazon-cloudwatch-agent/etc/nvidia.json
```

The measured agent status:

```bash
ssh -i <your-key.pem> ubuntu@<instance-ip> "sudo /opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl -a status; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv"
```

![CloudWatch agent status running and configured, with the T4 still at 0 MiB](screenshots/article/11-cloudwatch-agent.png)

*Figure. The CloudWatch agent is running and configured while the T4 is still idle.*

`"status": "running"` and `"configstatus": "configured"` mean the agent accepted the NVIDIA config. The CSV line is still the idle card. The CLI metric tables for this T4 run are in section 8. The console dashboard screenshots are in section 11, from the earlier measured runs. After the instance is gone, a dashboard for that instance ID has no new datapoints.

## 7. Try FP16, then the cheaper fit

On the instance:

```bash
python3 -m venv ~/vllm-venv
source ~/vllm-venv/bin/activate
pip install -U pip
pip install vllm
hf download unsloth/Llama-3.1-8B-Instruct
hf download hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4
```

This run used vLLM `0.35.0` and Python 3.11 on the Deep Learning AMI. The FP16 log recorded `revision=main`. The Hugging Face `main` commits checked on 20 December 2026 were `unsloth/Llama-3.1-8B-Instruct` at `4699cc75b550f9c6f3173fb80f4703b62d946aa5` and the AWQ build at `db1f81ad4b8c7e39777509fac66c652eb0a52f91`.

### 7.1 FP16 does not start

```bash
ssh -i <your-key.pem> ubuntu@<instance-ip> "source ~/vllm-venv/bin/activate && vllm serve unsloth/Llama-3.1-8B-Instruct --dtype half --max-model-len 4096"
```

`--dtype half` keeps the weights in FP16. `--max-model-len 4096` caps the reserved context. The server still has to place about 16 GB of weights on a card that `nvidia-smi` reports as 15,360 MiB.

![vLLM traceback ending in CUDA out of memory while loading FP16 Llama 3.1 8B on the T4](screenshots/article/12-fp16-oom.png)

*Figure. FP16 Llama 3.1 8B fails on the T4 with CUDA out of memory. The server never becomes ready.*

The traceback is longer than one screen. The line that matters is:

```
CUDA out of memory. Tried to allocate 1002.00 MiB. GPU 0 has a total capacity of 14.56 GiB of which 423.81 MiB is free. Including non-PyTorch memory, this process has 14.15 GiB memory in use.
```

CUDA reports `14.56 GiB` for this T4, a little under the `15360 MiB` in `nvidia-smi`. The process already held `14.15 GiB`. The next `1002.00 MiB` allocation failed. `Engine core initialization failed` means the server never became ready. No chat request was sent to the FP16 process.

The saved FP16 log from this T4 run starts the vLLM banner at `12:40:15 UTC` and records the out-of-memory failure at `12:40:32 UTC`. That is about 17 seconds from process start to the crash. It is a failure time, not a successful model-load time. The CloudWatch memory samples in section 8 show the AWQ load spanning `07:42`, `07:43`, and `07:44` local time.

```bash
ssh -i <your-key.pem> ubuntu@<instance-ip> nvidia-smi
```

![nvidia-smi after the FP16 crash showing 0 MiB used and no running GPU processes](screenshots/article/13-nvidia-smi-after-oom.png)

*Figure. After the FP16 crash the T4 is back to 0 MiB, and the instance is still running.*

The crash released the card. The instance is still running, and it is still billing.

### 7.2 AWQ fits on the same T4

Leave this server running:

```bash
ssh -i <your-key.pem> ubuntu@<instance-ip> "source ~/vllm-venv/bin/activate && vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --quantization awq --dtype half --max-model-len 4096 --host 0.0.0.0 --port 8000"
```

Wait for `Application startup complete`, then check memory from a second terminal:

```bash
ssh -i <your-key.pem> ubuntu@<instance-ip> nvidia-smi
```

![nvidia-smi with the AWQ server holding 12877 MiB of 15360 MiB](screenshots/article/14-nvidia-smi-awq-loaded.png)

*Figure. The AWQ server holds 12877 MiB of 15360 MiB. VLLM::EngineCore holds 12874 MiB.*

`12877MiB / 15360MiB` is the loaded server. `VLLM::EngineCore` holds `12874MiB`. The model fit. About 2.4 GiB remains. That is enough for this one-request lab. It is not a large cache for many concurrent long prompts.

`scripts/chat-aws.json` uses the same prompt as the Mac request:

```json
{
  "model": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
  "temperature": 0,
  "max_tokens": 64,
  "stream": false,
  "messages": [
    {"role": "user", "content": "What is the capital of France? Answer in one sentence."}
  ]
}
```

```bash
curl -s http://<instance-ip>:8000/v1/chat/completions -H "Content-Type: application/json" --data-binary @scripts/chat-aws.json
```

![AWS curl response from the T4 with the Paris answer and 8 completion tokens](screenshots/article/15-aws-curl.png)

*Figure. The T4 chat completion returns Paris. The raw reply is one line; the pretty-printed body is below.*

![Pretty-printed T4 curl response with Paris, 47 prompt tokens, and 8 completion tokens](screenshots/article/15-aws-curl-pretty.png)

*Figure. The same T4 reply, pretty-printed. Prompt tokens are 47 and completion tokens are 8.*

The answer is `The capital of France is Paris.` Prompt tokens are 47 and completion tokens are 8, the same counts as the local run. The model name in the reply is the AWQ build. The measured reply, pretty-printed and shortened to the fields that matter here, is:

```json
{
  "id": "chatcmpl-8cce0b2448dac9e6",
  "object": "chat.completion",
  "model": "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "The capital of France is Paris."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 47,
    "completion_tokens": 8,
    "total_tokens": 55
  },
  "system_fingerprint": "vllm-0.35.0-846c815b"
}
```

```bash
python scripts/token_timer.py --url http://<instance-ip>:8000/v1/chat/completions --model hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --max-tokens 64
```

![AWS token timer showing 8 tokens in 0.285 seconds and 28.107 tokens per second](screenshots/article/16-aws-token-timer.png)

*Figure. One T4 request printed a wall time of 0.285 seconds and 28.107 completion tokens per second.*

`wall_time_s` is `0.285`. `tokens_per_second` is `28.107`. `8 / 0.285` is about `28.070`. The script divides 8 completion tokens by the unrounded wall time, then rounds the wall time to milliseconds, so the printed rate and the printed wall time do not divide evenly. This rate includes HTTP and prefill. It is one short request on an otherwise idle server. Concurrent users and long prompts need their own measurement. This timer waits for the full JSON reply, so time to first token comes from the stream benchmark in section 11.

## 8. Read the CloudWatch tables

These tables are from the same T4 run as the walkthrough screenshots. Replace the instance ID and the time window with your own.

```bash
aws cloudwatch get-metric-statistics --namespace CWAgent --metric-name nvidia_smi_memory_used --dimensions Name=InstanceId,Value=<instance-id> Name=name,Value="Tesla T4" Name=index,Value=0 Name=arch,Value=Turing --start-time 2026-12-22T12:40:00Z --end-time 2026-12-22T12:53:00Z --period 60 --statistics Average --query 'sort_by(Datapoints,&Timestamp)[].{Time:Timestamp,MiB:Average}' --output table
```

![CloudWatch table of T4 GPU memory rising from 0 MiB to 5787, 6603, and 12877 MiB](screenshots/article/17-cloudwatch-gpu-memory.png)

*Figure. T4 GPU memory stays at 0 MiB, then rises through 5787 and 6603 MiB to 12877 MiB as the AWQ server loads.*

The table timestamps are local time, UTC-5. `0.0` MiB through `07:41` is the idle card. The FP16 load and crash finished inside one minute, so that spike did not lift the 1-minute average. `5787.0` MiB at `07:42` is the AWQ weights landing. `6603.0` MiB at `07:43` is the server still starting. `12877.0` MiB at `07:44` matches `nvidia-smi`.

```bash
aws cloudwatch get-metric-statistics --namespace CWAgent --metric-name nvidia_smi_utilization_gpu --dimensions Name=InstanceId,Value=<instance-id> Name=name,Value="Tesla T4" Name=index,Value=0 Name=arch,Value=Turing --start-time 2026-12-22T12:40:00Z --end-time 2026-12-22T12:53:00Z --period 60 --statistics Maximum --query 'sort_by(Datapoints,&Timestamp)[].{Time:Timestamp,Percent:Maximum}' --output table
```

![CloudWatch table of T4 GPU utilization staying at 0.0 percent for each minute](screenshots/article/19-cloudwatch-gpu-utilization.png)

*Figure. The 1-minute GPU utilization maximum stays at 0.0 percent while memory is high.*

Every 1-minute utilization maximum in this window is `0.0`. The model loaded, and the short requests finished, but neither lasted long enough to lift the sample. Memory was high. Compute utilization was not. The instance was still billed.

The console dashboard screenshots in section 11 are from the earlier measured runs, not from the 22 December T4 run. To recreate a dashboard on a new instance, replace the instance IDs in `cloudwatch/dashboard.json`, then run:

```bash
aws cloudwatch put-dashboard \
  --dashboard-name llm-inference-lab \
  --dashboard-body file://cloudwatch/dashboard.json
```

Capture the dashboard before inference, during model loading, during the request, and during the benchmark window, using the same time range for each capture. The T4 widgets use `Tesla T4`, index `0`, and architecture `Turing`, which matched this lab's `nvidia-smi` output. Give each H100 or H200 GPU index its own widget. The H100 widgets have to query `eu-north-1`, because that is where the H100 instance ran.

## 9. What the short test does and does not show

**Time to first token** is the wait until the first output token. The T4 timer did not stream, so that screenshot does not measure TTFT. The stream benchmark from the same T4 run did. One streamed request had a mean TTFT of `0.1307 s`. That wait was measured from this Mac. It includes the network path to the T4 in `us-east-1`.

**Inter-token latency** is the gap between later streamed content chunks. The same stream benchmark measured `0.0217 s` on that T4 run.

**Throughput** has two numbers in this lab, and they measure different things. `28.107` is the T4 timer rate: completion tokens divided by the full request wall time. `44.357` is the streamed chunk rate from the same run, counting 128 server-sent content chunks.

**Concurrency** was tested on the same T4 server. That run reached `161.207` streamed chunks per second at concurrency 4. One request cannot show batching by itself.

![T4 stream benchmark showing 44.357 streamed chunks per second, TTFT 0.1307 seconds, and inter-token latency 0.0217 seconds](screenshots/article/t4-stream-bench.png)

*Figure. The same T4 run streamed 128 chunks in 2.8857 seconds. Mean TTFT was 0.1307 seconds. The script prints the chunk rate as `aggregate_tokens_per_second`.*

**KV cache use** was not printed by a separate cache metric on the T4. The memory jump from idle to `12877 MiB` is the loaded server, including the cache vLLM reserved for `--max-model-len 4096`.

Quantization changed the result that mattered on this card: FP16 did not start, and AWQ did. The 8-token reply shows the server works. It does not show production latency, quality, or cost per million tokens. A cost-per-million figure from eight tokens would pretend this short request is a sustained serving rate.

## 10. Split the model only when one GPU is not enough

A second T4 was not launched. AWQ already answered on one card, so a split was unnecessary for this model.

If a model still does not fit, there are two common cuts.

**Pipeline parallelism** puts early layers on GPU A and later layers on GPU B. Each token crosses the link once, between the two halves. One request does not get faster. The model fits. This cut tolerates a slower network better than tensor parallelism.

**Tensor parallelism** cuts inside every layer. Both GPUs work on the same token and exchange partial results. On Llama 3.1 8B, with 32 layers, that exchange happens about twice per layer, so about 64 times per token. The messages are small. The cost is the wait. Inside one `p5.48xlarge` or `p5en.48xlarge`, the GPUs talk over NVSwitch. Between two `g4dn.xlarge` instances, they talk over the VPC network. The same tensor-parallel setting can win on NVSwitch and lose on Ethernet.

The H200 run in this lab used tensor parallelism inside one `p5en.48xlarge`. It did not split a model across two separate instances.

`p5en.48xlarge` has eight H200 GPUs. The H200 experiment used `--tensor-parallel-size 8`. Each loaded server reserved most of every card for the KV cache, so `nvidia-smi` looked nearly full even for the 8B models.

## 11. H100 and H200 measurements

`p5.4xlarge` and `p5en.48xlarge` are not available in every region. Check the offering in the region you intend to use:

```bash
aws ec2 describe-instance-type-offerings \
  --region <region> \
  --location-type availability-zone \
  --filters Name=instance-type,Values=p5.4xlarge,p5en.48xlarge \
  --query 'InstanceTypeOfferings[].{Type:InstanceType,AZ:Location}' \
  --output table
```

Create the key pair, the IP-restricted security group, and the CloudWatch instance role in that same region. Then launch. On-Demand launches of `p5.4xlarge` and `p5en.48xlarge` returned insufficient capacity. Spot succeeded for the H100 in `eu-north-1c` and for the H200 in `us-east-1b`. The Spot price records returned on 22 December 2026 for those zones were `$3.8104` per hour for `p5.4xlarge` and `$42.2282` per hour for `p5en.48xlarge`. Those are Spot prices, not the On-Demand Price List rates. The earlier H100 and H200 measurement runs used the Spot prices recorded on 21 December.

The H100 server commands match the T4 commands, without `--tensor-parallel-size`. The H200 servers add `--tensor-parallel-size 8`:

```bash
vllm serve unsloth/Llama-3.1-8B-Instruct --dtype half --max-model-len 4096 --tensor-parallel-size 8 --host 0.0.0.0 --port 8000
vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 --quantization awq --dtype half --max-model-len 4096 --tensor-parallel-size 8 --host 0.0.0.0 --port 8000
vllm serve context-labs/meta-llama-Llama-3.1-70b-instruct-FP16 --dtype half --max-model-len 4096 --tensor-parallel-size 8 --host 0.0.0.0 --port 8000
vllm serve hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4 --quantization awq --dtype half --max-model-len 4096 --tensor-parallel-size 8 --host 0.0.0.0 --port 8000
```

Stop one server before starting the next. Terminate the instance as soon as the measurements and screenshots are saved. One idle hour on the H200 node costs more than the whole T4 lab. The `$10` billing alarm from the T4 setup is too low for that node. Raise the threshold before you launch it.

The stream benchmark uses a different prompt from the Paris curl:

```bash
python scripts/stream_bench.py --url http://<instance-ip>:8000/v1/chat/completions --model <model-id> --max-tokens 128 --requests 1 --concurrency 1
python scripts/stream_bench.py --url http://<instance-ip>:8000/v1/chat/completions --model <model-id> --max-tokens 128 --requests 4 --concurrency 4
python scripts/stream_bench.py --url http://<instance-ip>:8000/v1/chat/completions --model <model-id> --max-tokens 64 --requests 8 --concurrency 2
```

The H100 and H200 instances used driver `595.112.13`, CUDA `13.2`, Python `3.11.18`, and vLLM `0.35.0`. The chat prompt was the same Paris question, temperature 0. The T4 row below is the same 22 December run as the walkthrough screenshots and the timer in section 7.

The stream columns below are chunk rates from `scripts/stream_bench.py`. The script labels them tokens per second. The timer rates from section 7 measure a different quantity.

| Run | `nvidia-smi` memory | Single-request chunks/s | Mean TTFT | Mean inter-token latency | Concurrency 4 chunks/s | Sustained chunks/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T4 AWQ 8B, 22 December run | `12877 / 15360 MiB` | 44.357 | 0.1307 s | 0.0217 s | 161.207 | 82.518 |
| H100 FP16 8B | `77877 / 81559 MiB` on the later instance | 113.815 | 0.3035 s | 0.0065 s | 444.168 | 179.617 |
| H100 AWQ 8B | `77935 / 81559 MiB` | 139.208 | 0.3903 s | 0.0042 s | 596.016 | 213.394 |
| H200 FP16 8B, 8 GPUs | `139899 / 143771 MiB` on each GPU | 172.239 | 0.465 s | 0.0022 s | 1198.97 | 469.238 |
| H200 AWQ 8B, 8 GPUs | `141299 / 143771 MiB` on each GPU | 273.658 | 0.167 s | 0.0024 s | 1043.489 | 421.716 |
| H200 FP16 70B, 8 GPUs, later run | `139677 / 143771 MiB` on each GPU | 109.99 | 0.446 s | 0.0056 s | 430.519 | 202.168 |
| H200 AWQ 70B, 8 GPUs | `141183 / 143771 MiB` on each GPU | 98.873 | 0.1306 s | 0.0092 s | 356.739 | 181.133 |

The H100 FP16 memory figure is from the later H100 instance. The H100 FP16 stream columns are from the earlier H100 run. The 70B FP16 row is entirely from the later H200 run. The sustained 70B FP16 screenshot printed `202.168` chunks/s.

On the eight-GPU H200 node, the 8B AWQ server was faster than the 8B FP16 server on the single streamed request: `273.658` chunks/s against `172.239`. Under concurrency 4, AWQ was slower: `1043.489` against `1198.97`. Under the sustained run, AWQ was also slower: `421.716` against `469.238`. I do not know why the AWQ server lost that lead once more than one request was in flight. The saved logs do not include a kernel profile or a repeated trial. Each of those cells is one short sample: 1 request, 4 requests, or 8 requests.

The H100 FP16 single-request TTFT was `0.3035 s`. The T4 AWQ single-request TTFT from the 22 December run was `0.1307 s`. The client was this Mac. The H100 ran in `eu-north-1`, and the T4 ran in `us-east-1`. From the Toronto area, the path to Stockholm is longer than the path to `us-east-1`, and that extra network delay can raise TTFT. No round-trip time was saved, so the `0.30 s` versus `0.13 s` gap cannot be split into network delay and server delay. Location is also not a complete explanation for every TTFT number. The H200 8B FP16 single-request TTFT was `0.465 s`, and that instance was in `us-east-1`.

![H100 FP16 nvidia-smi showing 77877 MiB used of 81559 MiB](screenshots/article/labeled/h100-fp16-nvidia.png)

*Figure. The later H100 FP16 server held `77877 MiB`. `VLLM::EngineCore` held `77868 MiB`.*

![H100 AWQ nvidia-smi showing 77935 MiB used of 81559 MiB](screenshots/article/labeled/h100-awq-nvidia.png)

*Figure. The H100 AWQ server held `77935 MiB`. vLLM EngineCore is using most of the card because vLLM reserves KV cache.*

![Eight H200 GPUs, each using 139899 MiB of 143771 MiB](screenshots/article/labeled/h200-fp16-memory.png)

*Figure. The 8B FP16 server was split across eight H200 GPUs. Each GPU reported `139899 MiB`.*

![Eight H200 GPUs, each using 141299 MiB, while the 8B AWQ server is loaded](screenshots/article/labeled/h200-awq-nvidia.png)

*Figure. The 8B AWQ server on eight H200 GPUs. Each GPU reported `141299 MiB`.*

![H200 8B AWQ curl response answering that the capital of France is Paris](screenshots/article/labeled/h200-awq-curl.png)

*Figure. The H200 8B AWQ server returned Paris. Usage was 47 prompt tokens and 8 completion tokens.*

![Eight H200 GPUs, each using 141183 MiB, while the 70B AWQ server is loaded](screenshots/article/labeled/h200-awq-70b-nvidia.png)

*Figure. The 70B AWQ server also used all eight H200 GPUs. Each GPU reported `141183 MiB`.*

![H200 70B AWQ curl response answering that the capital of France is Paris](screenshots/article/labeled/h200-awq-70b-curl.png)

*Figure. The 70B AWQ server returned the same Paris answer, with the same 47 and 8 token usage.*

![Eight H200 GPUs, each using 139677 MiB of 143771 MiB, while the 70B FP16 server is loaded](screenshots/article/labeled/h200-70b-fp16-nvidia.png)

*Figure. The later 70B FP16 server used all eight H200 GPUs. Each GPU reported `139677 MiB`.*

![H200 70B FP16 sustained benchmark showing 202.168 streamed chunks per second](screenshots/article/labeled/h200-70b-fp16-sustained.png)

*Figure. The 70B FP16 sustained run used 8 requests, concurrency 2, and `max_tokens` 64. It measured `202.168` streamed chunks/s.*

On the later H100 FP16 server, vLLM reported model loading of `14.96 GiB` and a KV cache of `483,840` tokens, or `118.12x` concurrency at 4096 tokens. On the H200 8B AWQ server, vLLM reported model loading of `0.69 GiB` per GPU and a KV cache of `8,785,920` tokens, or `2145.00x` concurrency at 4096 tokens. On the later H200 70B FP16 server, model loading was `16.45 GiB` per GPU and the KV cache was `3,022,848` tokens, or `738.00x` at 4096 tokens. On the H200 70B AWQ server, model loading was `4.73 GiB` per GPU and the KV cache was `3,379,200` tokens, or `825.00x` at 4096 tokens.

Do not read the H200 8B numbers as eight times one H100. The H200 run used eight GPUs and tensor parallelism. The H100 run used one GPU. The 70B models did not fit the T4 lab at all; they were served only on the eight-GPU H200 instance.

CloudWatch collected `nvidia_smi` metrics every 60 seconds. On the 22 December T4 run, the section 8 tables stayed at `12877` while AWQ was loaded, and the FP16 spike did not lift the 1-minute average. Every T4 utilization sample in that window was `0`. The H200 utilization peak on GPU 0 was `43`. A 60-second sample can miss a short request. The H100 CloudWatch memory series peaked at `25897` and never recorded the loaded AWQ value from `nvidia-smi`, so the H100 memory figure in the table comes from `nvidia-smi`, not from CloudWatch. The CloudWatch dashboard was created in `us-east-1` and included the H100 widgets from `eu-north-1`. The console screenshots below were captured from that dashboard. The time axis is UTC.

![CloudWatch dashboard showing T4, H100, and H200 GPU memory, utilization, and power](screenshots/article/cloudwatch/dashboard-overview-3.png)

*Figure. The lab dashboard. T4 memory peaks near 14.48K and then holds near 12.88K. H100 memory peaks at 25.9K. All eight H200 GPUs rise together to about 141.3K.*

![T4 GPU memory used, rising to 14.48K and then holding near 12.88K](screenshots/article/cloudwatch/t4-memory.png)

*Figure. T4 memory used on the second T4 run. The first peak is the FP16 attempt. The later plateau is the loaded AWQ server.*

![H100 GPU memory used, with one spike to 25.9K](screenshots/article/cloudwatch/h100-memory.png)

*Figure. H100 memory used in CloudWatch. The spike reaches 25.9K and does not show the loaded `nvidia-smi` value.*

![H200 GPU memory used on all eight GPUs, rising to about 141.3K](screenshots/article/cloudwatch/h200-memory.png)

*Figure. All eight H200 GPUs move together. Memory rises while a server is loaded and falls to 0 when that server is stopped.*

![H200 GPU 0 power draw during the measured runs](screenshots/article/cloudwatch/h200-power.png)

*Figure. H200 GPU 0 power. The higher plateaus line up with the loaded servers.*

## 12. Cost

These figures are clock time times the listed price. They are not the invoice. Cost Explorer had not posted the GPU compute charge when it was checked, so no billed GPU amount is published here. EBS, data transfer, and CloudWatch charges were not separated from the rest of the account.

The first T4 instance launched at `18:16:57 UTC`, termination was requested at `18:43:26 UTC`, and termination was confirmed at `18:50:24 UTC`. That is 2,007 seconds, or 0.5575 hours.

```
0.5575 hours × $0.526 per hour ≈ $0.29
```

The 100 GB volume was set to delete with the instance.

The H100 and H200 runs used Spot, so their cost estimate uses the Spot price records above, not the On-Demand rates.

The T4 rerun launched at `23:36:18 UTC` and was terminated by `00:01:12 UTC`, about 0.415 hours. At `$0.526` per hour that is about `$0.22`.

The H100 launched at `00:05:59 UTC` and was terminated by `00:26:08 UTC`, about 0.3358 hours. At the `$3.7161` Spot price that is about `$1.25`.

The H200 launched at `00:06:04 UTC` and was terminated by `01:20:20 UTC`, about 1.2378 hours. At the `$41.2473` Spot price that is about `$51.05`.

The 22 December instances used to close the missing measurements are separate clock-time estimates. The T4 launched at `12:27:35 UTC` and was confirmed terminated by `13:02:14 UTC`, about 0.5775 hours. At `$0.526` per hour that is about `$0.30`. The H100 launched at `12:27:53 UTC` and was confirmed terminated by `12:58:56 UTC`, about 0.5175 hours. At the `$3.8104` Spot price that is about `$1.97`. The H200 launched at `12:27:39 UTC` and was confirmed terminated by `13:03:16 UTC`, about 0.5936 hours. At the `$42.2282` Spot price that is about `$25.07`.

## 13. Tear it down

```bash
aws ec2 terminate-instances --instance-ids "$INSTANCE_ID"
aws ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].{Id:InstanceId,Type:InstanceType,State:State.Name}' --output json
```

![Describe-instances JSON returning an empty list after teardown](screenshots/article/18-ec2-terminated.png)

*Figure. After termination, no pending, running, stopping, or stopped instance remains.*

`[]` means no pending, running, stopping, or stopped instance remains.

```bash
aws ec2 delete-security-group --group-id "$SG_ID"
aws ec2 delete-key-pair --key-name llm-inference-lab
aws iam remove-role-from-instance-profile --instance-profile-name llm-inference-lab-cw --role-name llm-inference-lab-cw
aws iam delete-instance-profile --instance-profile-name llm-inference-lab-cw
aws iam detach-role-policy --role-name llm-inference-lab-cw --policy-arn arn:aws:iam::aws:policy/CloudWatchAgentServerPolicy
aws iam delete-role --role-name llm-inference-lab-cw
aws cloudwatch delete-alarms --alarm-names llm-inference-lab-billing
```

![Empty JSON results for volumes, the lab key pair, the lab security group, and the lab billing alarm](screenshots/article/22-aws-cleanup.png)

*Figure. Volumes, the lab key pair, the lab security group, and the billing alarm all return empty results.*

Each `[]` is an empty result. After this lab, the IAM role and instance profile checks also returned `[]`. A stopped instance is not a finished teardown if the volume is still there.

## 14. When the T4 is enough, and when it is not

A T4 is enough for a small model, a quantized 8B model, and a lab that needs to see OOM, `nvidia-smi`, and idle cost. It is a weak choice for FP16 8B with a long context, and it cannot hold a 70B FP16 model at all.

One H100, on `p5.4xlarge`, is the step up when the model and cache fit in 80 GiB and one GPU is enough. In this lab, Llama 3.1 8B FP16 and AWQ both served on that one H100. H200 matters when 80 GiB is the limit: longer context, more concurrent cache, or a weight file that does not fit on H100. On AWS, that H200 capacity arrives as an eight-GPU `p5en.48xlarge`, so the serving plan has to include tensor parallelism. That instance type is not available in every region. The 70B FP16 and 70B AWQ servers in this lab ran only on the eight-GPU H200 instance.

A successful `curl` is not production readiness. Production serving also needs batching, a queue, health checks, a plan for a dead GPU, and a load test that is longer than one sentence. Autoscaling a GPU node is slower than autoscaling a web process, because the weights and the engine still have to load.

## 15. Hardware reference

These names are here so the T4 lab is not mistaken for the whole AWS GPU catalogue. None of them were launched.

| Instance | Accelerator | Notes |
| --- | --- | --- |
| `g7.2xlarge` | 1 × NVIDIA RTX PRO 4500, 32 GiB | Newer G7 inference node |
| `g7e.2xlarge` | 1 × NVIDIA RTX PRO Server 6000, 96 GiB | G7e, larger GPU memory |
| `p6-b200.48xlarge` | 8 × B200, 1,432 GiB total | Blackwell |
| `p6e-gb200.36xlarge` | 4 × B200, 740 GiB total | Grace-Blackwell, UltraServer only |
| `p7-rubin.48xlarge` | 8 × Rubin, 2,016 GB | Newer P7 GPU node |
| `trn3.48xlarge` | 16 × Trainium3, 2,304 GiB | AWS Trainium, not an NVIDIA GPU. vLLM and `nvidia-smi` from this lab do not apply |

Trainium instances use the Neuron SDK. They are a different software path from the CUDA lab above.

## 16. Reproduce the T4 lab

The companion repo is [aws-llm-inference-lab](https://github.com/Junnygram/aws-llm-inference-lab). It contains the request bodies, the token timer, the stream benchmark, the CloudWatch agent config, and cleanup commands. Run the T4 steps in this order: alarm, key pair, security group, instance role, launch, CloudWatch agent, FP16 attempt, AWQ serve, curl, timer, CloudWatch tables, terminate, delete.

The H100 and H200 runs used the same vLLM chat API, the same Paris prompt, and `scripts/stream_bench.py`. Check that the region offers the instance type, then check capacity. The H200 servers added `--tensor-parallel-size 8`. Terminate each instance as soon as its measurements and screenshots are saved.

## Cheat sheet

**Memory**
- Model size is about parameters times bytes per parameter.
- A model that matches the advertised GPU memory does not fit, because the KV cache and the serving engine need room too.
- KV cache grows with context length and with concurrent requests.
- vLLM reserves most of the leftover GPU memory for KV cache, so a loaded server can look nearly full even for an 8B model.

**Inference**
- Prefill reads the prompt. Decode writes one token at a time.
- Time to first token, the timer rate, and the stream chunk rate answer different questions.
- A time-to-first-token comparison across regions includes the client network path.
- A 1-minute GPU utilization sample can miss a short request.

**Cost**
- Check that the region offers the instance type, then check quota and capacity before launch.
- Spot and On-Demand prices are different numbers. Do not mix them.
- An idle loaded GPU still costs the full hourly rate.
- Terminate the instance and confirm the volume is gone.

**Order of work**
1. Run the model locally if you can.
2. Try the cheaper fit on one GPU.
3. Move to a larger GPU only if the model still does not fit.
4. Split across GPUs only after that.
5. Read memory, utilization, latency, and cost together.
6. Tear the lab down.

## Conclusion

The T4 lab answered one question with measurements. FP16 Llama 3.1 8B did not fit on one T4. The failure was `CUDA out of memory` while the process already held `14.15 GiB`. The AWQ build of the same model fit at `12877 MiB`, returned the Paris answer, and left the GPU at 0 percent 1-minute utilization between short requests. The streamed request from that same run measured `44.357` chunks/s. The instance was terminated, and the lab key pair, security group, role, and alarm were deleted.

H100 and H200 change the memory ceiling and the hourly price. They do not change the order of work: check that the region offers the instance, check the quota, watch GPU memory separately from GPU utilization, try the cheaper fit before a second GPU, and turn the instance off when the measurement is done. The H100 served 8B FP16 on one card, and the loaded FP16 server held `77877 MiB`. The H200 served 8B and 70B only as an eight-GPU tensor-parallel node. The 70B FP16 sustained run measured `202.168` chunks/s. After the measurements, those instances, their volumes, the lab key pairs, security groups, IAM role, and billing alarm were deleted.

## Tags

`aws`, `vllm`, `gpu`, `llm`, `machine-learning`

## Further reading

- [Amazon EC2 accelerated computing instance specifications](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html)
- [Amazon EC2 P5 instances](https://aws.amazon.com/ec2/instance-types/p5/)
- [Amazon EC2 P6 instances](https://aws.amazon.com/ec2/instance-types/p6/)
- [Amazon EC2 P7 instances](https://aws.amazon.com/ec2/instance-types/p7/)
- [CloudWatch NVIDIA GPU metrics on EC2](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/Solution-NVIDIA-GPU-On-EC2.html)
- [vLLM documentation](https://docs.vllm.ai/)
- [MLX LM](https://github.com/ml-explore/mlx-lm)
- [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)
- [NVIDIA H100 specifications](https://www.nvidia.com/en-us/data-center/h100/)
- [NVIDIA H200 specifications](https://www.nvidia.com/en-us/data-center/h200/)
- [aws-llm-inference-lab](https://github.com/Junnygram/aws-llm-inference-lab)
