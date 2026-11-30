"""Verify actual CUDA execution before launching the full Whisper experiment."""
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the training environment")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The configured BF16 run is unsupported")
    torch.manual_seed(42)
    left = torch.randn(256, 256, device="cuda", requires_grad=True)
    right = torch.randn(256, 256, device="cuda", requires_grad=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = left @ right
        loss = output.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    if not torch.isfinite(loss) or not torch.isfinite(left.grad).all() or not torch.isfinite(right.grad).all():
        raise RuntimeError("CUDA forward/backward produced non-finite values")
    free, total = torch.cuda.mem_get_info()
    result = dict(status="passed", verified_at=datetime.now(timezone(timedelta(hours=5))).isoformat(),
        packages={name: version(name) for name in ("torch", "transformers", "accelerate", "jiwer")},
        cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0), free_vram_bytes=free, total_vram_bytes=total,
        bf16_supported=True, output_dtype=str(output.dtype), finite_forward_backward=True,
        note="Environment check only; full baseline and fine-tuning are recorded separately")
    (ROOT/"reports/checks/WHISPER_CUDA_ENVIRONMENT.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
