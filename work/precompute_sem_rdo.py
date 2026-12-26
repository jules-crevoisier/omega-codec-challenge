#!/usr/bin/env python3
import argparse
import sys
import time
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK))

from phase3_rdo_probe24 import H, W, load_active_renderer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()

    s_idx, e_idx = args.start, args.end
    assert 0 <= s_idx < e_idx <= 600
    torch.set_num_threads(2)

    tok = np.load(WORK / "tok_rdo_600.npy")
    out_path = WORK / "sem_rdo_600.f16"
    expected_bytes = 600 * 3 * H * W * 2
    mode = "r+" if (out_path.exists() and out_path.stat().st_size == expected_bytes) else "w+"
    sem_mm = np.memmap(out_path, mode=mode, dtype=np.float16, shape=(600, 3, H, W))

    renderer = load_active_renderer().to(memory_format=torch.channels_last).eval()
    for p in renderer.parameters():
        p.requires_grad_(False)

    t0 = time.time()
    vmin, vmax = 1e9, -1e9
    with torch.inference_mode():
        for s in range(s_idx, e_idx, args.batch_size):
            e = min(s + args.batch_size, e_idx)
            t_b = torch.from_numpy(tok[s:e]).long()
            i_b = torch.arange(s, e, dtype=torch.long)
            rgb = renderer(t_b, i_b).clamp(0.0, 255.0).contiguous()
            arr = rgb.numpy().astype(np.float16)
            sem_mm[s:e] = arr
            vmin = min(vmin, float(arr.min()))
            vmax = max(vmax, float(arr.max()))
            if (e - s_idx) % 80 == 0 or e == e_idx:
                print(f"  rendered [{s_idx}:{e}] ({time.time() - t0:.1f}s)", flush=True)
    sem_mm.flush()
    print(f"DONE sem_rdo_600[{s_idx}:{e_idx}] in {time.time() - t0:.1f}s | min={vmin:.2f}, max={vmax:.2f}", flush=True)


if __name__ == "__main__":
    main()
