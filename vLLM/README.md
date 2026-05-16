# vLLM

## AWS

Let's try AWS with NVIDIA (this trial was successful)!

```bash
eksctl create cluster \
  --name gemma4-cluster \
  --region us-east-1 \
  --nodegroup-name gpu-nodes \
  --node-volume-size 200 \
  --node-type g5.24xlarge \
  --nodes 1 \
  --nodes-min 1 \
  --nodes-max 1 \
  --managed
```
```bash
aws eks update-kubeconfig --region us-east-1 --name gemma4-cluster
```

The nvidia devices should already be exposed. Create token (and if you do not have one, create a read only token in the Hugging Face interface):

```bash
. .env
kubectl create secret generic hf-token --from-literal=token=$HF_TOKEN
```

And the deployment.

```bash
kubectl apply -f deployment-cuda.yaml
```

A successful startup will show the application APIServer starting. This also shows requests being made by me.

```console
(APIServer pid=1) INFO 05-16 03:20:02 [launcher.py:46] Route: /v1/messages, Methods: POST
(APIServer pid=1) INFO 05-16 03:20:02 [launcher.py:46] Route: /v1/messages/count_tokens, Methods: POST
(APIServer pid=1) INFO 05-16 03:20:02 [launcher.py:46] Route: /inference/v1/generate, Methods: POST
(APIServer pid=1) INFO 05-16 03:20:02 [launcher.py:46] Route: /scale_elastic_ep, Methods: POST
(APIServer pid=1) INFO 05-16 03:20:02 [launcher.py:46] Route: /is_scaling_elastic_ep, Methods: POST
(APIServer pid=1) INFO 05-16 03:20:02 [launcher.py:46] Route: /generative_scoring, Methods: POST
(APIServer pid=1) INFO 05-16 03:20:02 [launcher.py:46] Route: /v1/chat/completions/render, Methods: POST
(APIServer pid=1) INFO 05-16 03:20:02 [launcher.py:46] Route: /v1/completions/render, Methods: POST
(APIServer pid=1) INFO:     Started server process [1]
(APIServer pid=1) INFO:     Waiting for application startup.
(APIServer pid=1) INFO:     Application startup complete.
(Worker_TP0 pid=710) WARNING 05-16 03:29:00 [jit_monitor.py:103] Triton kernel JIT compilation during inference: _compute_slot_mapping_kernel. This causes a latency spike; consider extending warmup to cover this shape/config.
(Worker_TP0 pid=710) WARNING 05-16 03:29:01 [jit_monitor.py:103] Triton kernel JIT compilation during inference: kernel_unified_attention. This causes a latency spike; consider extending warmup to cover this shape/config.
(APIServer pid=1) INFO 05-16 03:29:02 [loggers.py:271] Engine 000: Avg prompt throughput: 2.7 tokens/s, Avg generation throughput: 0.1 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 0.3%, Prefix cache hit rate: 0.0%
(APIServer pid=1) INFO 05-16 03:29:12 [loggers.py:271] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 24.3 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 2.9%, Prefix cache hit rate: 0.0%
(APIServer pid=1) INFO 05-16 03:29:22 [loggers.py:271] Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: 25.2 tokens/s, Running: 1 reqs, Waiting: 0 reqs, GPU KV cache usage: 5.6%, Prefix cache hit rate: 0.0%
```

Then wait about 10 minutes for the full startup, and expose the pod port.

```bash
kubectl port-forward deployment/vllm-gemma4 8000:8000
```

If you want production (or on premises) it is better to create a service. This needs the actual host node to be open to that.

```bash
kubectl apply -f service.yaml
kubectl get svc vllm-gemma4-service
```

Assuming local, try making a call.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "google/gemma-4-31B-it",
    "messages": [
      {"role": "user", "content": "Explain why the sky is blue using the reasoning style of a physicist."}
    ],
    "max_tokens": 512
  }' | jq
```
```console
{
  "id": "chatcmpl-94d9d43ea7943bf2",
  "object": "chat.completion",
  "created": 1778902261,
  "prompt_routed_experts": null,
  "model": "google/gemma-4-31B-it",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "To explain why the sky is blue, we must analyze the interaction between electromagnetic radiation (sunlight) and the particulate matter of the Earth's atmosphere. The phenomenon is governed by a process known as **Rayleigh scattering**.\n\nHere is the derivation of the explanation from a physical perspective.\n\n### 1. The Nature of the Source\nSunlight is \"white\" light, meaning it is a polychromatic spectrum consisting of a broad range of wavelengths, from the long-wavelength infrared ($\\approx 700\\text{ nm}$) to the short-wavelength ultraviolet ($\\approx 400\\text{ nm}$). In a vacuum, all these wavelengths travel at the constant speed $c$ and propagate in a straight line.\n\n### 2. The Medium: Atmospheric Composition\nThe Earth's atmosphere is primarily composed of nitrogen ($\\text{N}_2$) and oxygen ($\\text{O}_2$) molecules. From a physicist's perspective, these molecules are significantly smaller than the wavelength of visible light. When the size of the scattering particle $r$ is much smaller than the wavelength $\\lambda$ (specifically $r \\ll \\lambda$), we enter the regime of Rayleigh scattering.\n\n### 3. The Mechanism: Induced Dipole Oscillation\nAs an electromagnetic wave (light) passes through the atmosphere, its oscillating electric field exerts a force on the electrons within the gas molecules. This causes the electrons to oscillate at the same frequency as the incoming light, effectively turning the molecule into a tiny **oscillating electric dipole**.\n\nAn oscillating dipole radiates energy in all directions. In simpler terms, the molecule absorbs the incoming photon and almost instantaneously re-emits it.\n\n### 4. The Wavelength Dependency (The Mathematical Core)\nThe efficiency of this scattering is not uniform across the spectrum. According to the Rayleigh scattering law, the intensity of the scattered light $I$ is inversely proportional to the fourth power of the wavelength $\\lambda$:\n\n$$I \\propto \\frac{1}{\\lambda^4}$$\n\nThis power law is the critical piece of physics. It implies that shorter wavelengths are scattered far more efficiently than longer wavelengths. \n\nTo quantify this:\n*   **Blue light** has a wavelength of approximately $450\\text{ nm}$.\n*   **Red light** has a wavelength of approximately $650\\text{ nm}$.\n\nThe ratio of scattering intensity between blue and red light is roughly:\n$$\\left( \\frac{650}{450}",
        "refusal": null,
        "annotations": null,
        "audio": null,
        "function_call": null,
        "tool_calls": [],
        "reasoning": null
      },
      "logprobs": null,
      "finish_reason": "length",
      "stop_reason": null,
      "token_ids": null,
      "routed_experts": null
    }
  ],
  "service_tier": null,
  "system_fingerprint": "vllm-0.21.0-tp4-a205ae6a",
  "usage": {
    "prompt_tokens": 27,
    "total_tokens": 539,
    "completion_tokens": 512,
    "prompt_tokens_details": null
  },
  "prompt_logprobs": null,
  "prompt_token_ids": null,
  "prompt_text": null,
  "kv_transfer_params": null
}
```

You can shell into the pod to see GPU utilization.

```console
root@vllm-gemma4-54dc9f5598-8fnbk:/vllm-workspace# nvidia-smi
Sat May 16 03:29:44 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.159.03             Driver Version: 580.159.03     CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA A10G                    On  |   00000000:00:1B.0 Off |                    0 |
|  0%   39C    P0            164W /  300W |   22382MiB /  23028MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   1  NVIDIA A10G                    On  |   00000000:00:1C.0 Off |                    0 |
|  0%   38C    P0            174W /  300W |   22382MiB /  23028MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   2  NVIDIA A10G                    On  |   00000000:00:1D.0 Off |                    0 |
|  0%   40C    P0            176W /  300W |   22382MiB /  23028MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
|   3  NVIDIA A10G                    On  |   00000000:00:1E.0 Off |                    0 |
|  0%   39C    P0            173W /  300W |   22382MiB /  23028MiB |    100%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

Delete when done.

```bash
eksctl delete cluster  --name gemma4-cluster --region us-east-1 --wait
```

## Google Cloud

Let's try to get GPUs (NVIDIA) (not I got a STOCKOUT error).

```bash
gcloud container clusters create gemma4-gpu-cluster \
    --machine-type=g2-standard-24 \
    --zone=us-central1 \
    --accelerator=type=nvidia-l4,count=2 \
    --num-nodes=1 \
    --min-nodes=0 \
    --max-nodes=2 \
    --enable-autoscaling \
    --workload-pool=$(gcloud config get-value project).svc.id.goog \
    --logging=SYSTEM,WORKLOAD \
    --monitoring=SYSTEM \
    --scopes=https://www.googleapis.com/auth/cloud-platform \
    --addons=HorizontalPodAutoscaling,HttpLoadBalancing
```

Nope, above did not work. STOCKOUT ERROR.
Install drivers, etc.

```bash
# Get credentials for your new cluster
gcloud container clusters get-credentials gemma4-gpu-cluster --region=us-central1

# Apply the NVIDIA driver daemonset
kubectl apply -f https://raw.githubusercontent.com/GoogleCloudPlatform/container-engine-accelerators/master/nvidia-driver-installer/cos/daemonset-preloaded-latest.yaml
```

Create token:

```bash
kubectl create secret generic hf-token --from-literal=token=${YOUR_HF_TOKEN}
```

## On-premises Usernetes Attempt

Let's first download and stage our data. I will use my lustre space at `/p/lustre1/sochat1/`.
Following the instructions [here](https://huggingface.co/google/gemma-4-31B-it). You usually need to do:

```bash
module load python/3.12
pip3 install --upgrade huggingface_hub
hf auth login

export HF_HOME=/p/lustre1/sochat1/hf.cache/
hf download google/gemma-4-31B-it \
    --cache-dir /p/lustre1/sochat1/hf.cache/ \
    --local-dir /p/lustre1/sochat1/hf.cache/google--gemma-4-31B-it \
    --max-workers $(nproc)
```

Before deploying usernetes, add a mount to the docker compose like:

```bash
 - /p/lustre1/sochat1/hf.cache:/p/lustre1/sochat1/hf.cache:ro
```

Note we are mounting as read only to be safe. Bring up usernetes. You can install the [ROCm/k8s-device-plugin](https://github.com/ROCm/k8s-device-plugin) to expose GPU devices to your pods.

```bash
. source_env.sh
kubectl create -f https://raw.githubusercontent.com/ROCm/k8s-device-plugin/master/k8s-ds-amdgpu-dp.yaml
```

## Deployment

```bash
kubectl apply -f deployment.yaml
```

Shell in, activate the view, and run lammps. Adjust the number of nodes (size) for your cluster.

```bash
flux run -N1 --ntasks 48 -o cpu-affinity=per-task lmp -v x 2 -v y 2 -v z 2 -in ./in.reaxc.hns -nocite
```

# Create a test workflow that uses GPU (takes a bit to pull)

```bash
# test rocminfo, or rocm-smi inside the pod
kubectl apply -f ./service/gpus/pytorch-amd-interactive.yaml
```
When we can figure out the right container, this should work inside (latest segfaults, likely incompatible, and I have not been able to use older versions due to whiteout file issues).

```python
import torch
if torch.cuda.is_available():
  print(f"GPU is available. Device count: {torch.cuda.device_count()}")
  print(f"Device name: {torch.cuda.get_device_name(0)}")
  x = torch.ones(3, 3, device='cuda')
  y = torch.ones(3, 3, device='cuda') * 2
  z = x + y
  print(f"Result of tensor addition on GPU: {z}")
```
