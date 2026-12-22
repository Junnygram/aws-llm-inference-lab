# Troubleshooting

## FP16 CUDA out of memory

This is the expected T4 result for Llama 3.1 8B in FP16. The measured failure was:

```
CUDA out of memory. Tried to allocate 1002.00 MiB. GPU 0 has a total capacity of 14.56 GiB of which 423.81 MiB is free. Including non-PyTorch memory, this process has 14.15 GiB memory in use.
```

Stop that process, confirm `nvidia-smi` is back to 0 MiB, then serve the AWQ build.

## SSH timeout

The security group allows only your current public IP. If your IP changed, update the `/32` rule. Do not open port 22 or port 8000 to `0.0.0.0/0`.

## CloudWatch has no NVIDIA metrics

Confirm the instance profile is attached, the agent status is `running`, and the metric dimensions match `nvidia-smi`: GPU name, index, and architecture. A 1-minute period can miss a short request. Memory can be high while utilization stays at 0.

## curl connection refused

Wait for `Application startup complete`. Port 8000 must be allowed from your IP, and vLLM must be started with `--host 0.0.0.0`.
