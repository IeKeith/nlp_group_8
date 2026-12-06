#!/usr/bin/env bash
# One-time setup on the SUTD GPU cluster (JupyterHub). Run from a JupyterLab Terminal:
#     bash scripts/setup_cluster.sh
# Creates the venv "finetune" inside the project folder. It REUSES the cluster's CUDA build of
# torch (--system-site-packages: torch 2.11.0+cu128 supports the Blackwell GPU), so no 3 GB torch
# download. Then registers it as the Jupyter kernel "Python (finetune)".
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -d finetune ]; then
    python -m venv --system-site-packages finetune
fi
source finetune/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt ipykernel
# Fast Triton kernels for the Gated DeltaNet layers (3 of every 4 layers). Without them transformers
# uses a correct but much slower PyTorch fallback. Best effort: setup continues if it fails.
python -m pip install flash-linear-attention || echo "WARNING: flash-linear-attention not installed (runs will be slower)"
# Best effort: on some cluster images ~/.local/share/jupyter is not writable ("Operation not
# permitted"). scripts/overnight.py does not need this kernel (it builds its own from the venv).
python -m ipykernel install --user --name finetune --display-name "Python (finetune)" \
    || echo "WARNING: could not register the Jupyter kernel 'Python (finetune)' (overnight.py still works)"

echo "---- checks ----"
python - <<'EOF'
import torch, transformers, peft, bitsandbytes as bnb
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.is_available())
print("transformers", transformers.__version__, "| peft", peft.__version__, "| bitsandbytes", bnb.__version__)
q = bnb.functional.quantize_4bit(torch.randn(64, 64, device="cuda", dtype=torch.bfloat16))[0]
print("4-bit quantisation on GPU OK:", tuple(q.shape))
try:
    import fla  # noqa: F401
    print("flash-linear-attention: installed (fast DeltaNet kernels)")
except Exception as e:
    print("flash-linear-attention: NOT available, slower fallback will be used:", type(e).__name__)
EOF
echo "Done. In JupyterLab pick the kernel 'Python (finetune)'. In a terminal: source finetune/bin/activate"
