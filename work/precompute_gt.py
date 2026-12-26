#!/usr/bin/env python3
import subprocess
import sys
import time
from pathlib import Path
import einops
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
WORK = REPO / "work"

from frame_utils import AVVideoDataset, seq_len
from modules import DistortionNet, segnet_sd_path, posenet_sd_path

def main():
    torch.set_num_threads(2)
    device = torch.device("cpu")
    net = DistortionNet().eval().to(device)
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, device)

    names = (REPO / "public_test_video_names.txt").read_text().splitlines()
    ds = AVVideoDataset(names, data_dir=REPO / "videos", batch_size=8, device=device)
    ds.prepare_data()

    gt_seg = np.empty((600, 384, 512), dtype=np.uint8)
    gt_pose = np.empty((600, 6), dtype=np.float32)

    t_decode = 0.0
    t_prep = 0.0
    t_pose = 0.0
    t_seg = 0.0
    idx = 0

    t_all = time.time()
    it = iter(ds)
    with torch.inference_mode():
        while True:
            t0 = time.time()
            try:
                _, _, batch = next(it)
            except StopIteration:
                break
            t1 = time.time()
            t_decode += t1 - t0

            b = batch.shape[0]
            x = einops.rearrange(batch, "b t h w c -> b t c h w", b=b, t=seq_len, c=3).float()
            pin = net.posenet.preprocess_input(x)
            sin = net.segnet.preprocess_input(x)
            t2 = time.time()
            t_prep += t2 - t1

            pout = net.posenet(pin)["pose"][..., :6]
            t3 = time.time()
            t_pose += t3 - t2

            sout = net.segnet(sin)
            t4 = time.time()
            t_seg += t4 - t3

            gt_pose[idx:idx + b] = pout.numpy()
            gt_seg[idx:idx + b] = sout.argmax(dim=1).numpy().astype(np.uint8)
            idx += b
            if idx % 80 == 0 or idx == 600:
                print(f"processed {idx}/600 | elapsed {time.time() - t_all:.1f}s (dec {t_decode:.1f}s, prep {t_prep:.1f}s, pose {t_pose:.1f}s, seg {t_seg:.1f}s)", flush=True)

    assert idx == 600, f"Expected 600 samples, got {idx}"
    np.save(WORK / "gt_seg.npy", gt_seg)
    np.save(WORK / "gt_pose.npy", gt_pose)
    gt_seg.tofile(WORK / "gt_seg.u8")
    print(f"Saved gt_seg.npy & gt_pose.npy in {time.time() - t_all:.1f}s", flush=True)

    gt_seg[:60].tofile(WORK / "gt_seg60.u8")
    params = (WORK / "ref_pr158/encoder_params.txt").read_text().split()
    t0 = time.time()
    subprocess.check_call([str(WORK / "tcm_cli"), "e", str(WORK / "gt_seg60.u8"), str(WORK / "gt_seg60.tcm"), *params])
    dt = time.time() - t0
    sz = (WORK / "gt_seg60.tcm").stat().st_size
    print(f"gt_seg60.tcm compressed size: {sz:,} bytes (extrapolated 600f ~ {sz*10:,} bytes, encode time {dt:.1f}s)", flush=True)

if __name__ == "__main__":
    main()
