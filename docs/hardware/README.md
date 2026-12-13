# Hardware

Inference machines in the fleet, by role. Each profile covers the physical box — CPU, board, GPUs, RAM, disks, PCIe topology — and what's deployed on it. Serving configs live in the [model cards](../../models/); general GPU methodology lives in [multi-GPU model placement](../multi-gpu-model-placement.md) and [KV-cache sizing](../kv-cache-sizing.md).

| Machine | CPU | GPUs (VRAM) | RAM | Role | Status |
|---------|-----|-------------|-----|------|--------|
| [GPU server](gpu-server.md) | AMD Ryzen 5 5600X (6C/12T) | 2× RTX 3090 (48 GB) | 64 GB (2×32 SO-DIMM via adapters) | Primary multi-GPU inference | Active |
| [Backup / inference box](backup-single-3060.md) | Intel i3-9100 (4C) | 1× RTX 3060 (12 GB) | 48 GB | Data backup + llama.cpp endpoint (35B resident, on-demand 27B / 125B via the box's model-mux) | Active |
| [Laptop](laptop.md) | AMD Ryzen 7 7840U (8C/16T) | Radeon 780M iGPU | 96 GB | Vulkan / iGPU experiments | Active |
| [Secondary GPU server](secondary-gpu-server.md) | Intel i5-7400 (4C/4T) | 1× RTX 3060 12 GB (host) + GTX 1050 + GT 1030 2 GB (VFIO → 4-vCPU VM) | 32 GB (4×8 GB) | Auxiliary GPU host: host-level llama.cpp 35B endpoint + WhisperX ASR VM | Active |
| [Pascal laptop](pascal-laptop.md) | Intel i5-7300HQ (4C, no HT) | 1× GTX 1060 6 GB Max-Q (Pascal) | 16 GB (2×8 matched DDR4-3200 — the ~19–20 GB/s wall is CPU-side, module-independent) | 35B 96K endpoint + Pascal test bed (NixOS, AC-only) | Active |
| [BD775i SE](bd775i.md) | AMD Ryzen 7 7745HX (8C/16T) | 1× RTX 3060 (12 GB) | 96 GB DDR5 (2×48 GiB, dual channel, 5200 MT/s; 96 GB since 2026-12-13) | Hybrid CPU/GPU research node: Qwen4-35B-A3B boot-resident, Inkling 2 Mini console, Flash-Next on demand (NixOS, AC-only, WOL from S5 and one relay-cut wake) | 2026-12-13 |

**Secondary GPU server motherboard:** Gigabyte B250-HD3P (ATX, Intel B250).
