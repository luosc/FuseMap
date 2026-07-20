"""Fail-fast validation for the CUDA environment used by FuseMap."""

from __future__ import annotations

import os
import sys


def main() -> int:
    os.environ.setdefault("DGLBACKEND", "pytorch")

    import dgl
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; refusing a CPU-only FuseMap setup")

    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    architectures = torch.cuda.get_arch_list()

    if capability[0] in {10, 12}:
        cuda_major, cuda_minor = map(int, torch.version.cuda.split(".")[:2])
        if (cuda_major, cuda_minor) < (12, 8):
            raise RuntimeError(
                f"Blackwell requires CUDA 12.8 or newer; found {torch.version.cuda}"
            )
        required_architecture = f"sm_{capability[0]}{capability[1]}"
        if required_architecture not in architectures:
            raise RuntimeError(
                "This PyTorch build does not contain native "
                f"{required_architecture} support"
            )

    left = torch.randn((1024, 1024), device=device)
    right = torch.randn((1024, 1024), device=device)
    result = left @ right
    torch.cuda.synchronize(device)
    if not torch.isfinite(result).all().item():
        raise RuntimeError("CUDA matrix multiplication produced non-finite values")

    graph = dgl.graph(([0, 1, 2], [1, 2, 0]))
    if graph.num_nodes() != 3 or graph.num_edges() != 3:
        raise RuntimeError("DGL CPU graph construction failed")

    import fusemap
    from fusemap.model import Discriminator

    model = Discriminator(latent_dim=64, n_atlas=2, dropout_rate=0).to(device)
    predictions = model(torch.randn((16, 64), device=device))
    if predictions.shape != (16, 2) or predictions.device != device:
        raise RuntimeError("FuseMap model did not execute on the CUDA device")

    print(f"python={sys.version.split()[0]}")
    print(f"torch={torch.__version__}")
    print(f"cuda_runtime={torch.version.cuda}")
    print(f"gpu={properties.name}")
    print(f"compute_capability={capability[0]}.{capability[1]}")
    print(f"gpu_memory_mib={properties.total_memory // 1024**2}")
    print(f"dgl={dgl.__version__}")
    print(f"fusemap={fusemap.__file__}")
    print(f"fusemap_model_device={predictions.device}")
    print("status=ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
