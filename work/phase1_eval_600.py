#!/usr/bin/env python3
import argparse
import ctypes
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REPO / "work/ref_pr158"))

import dz_motion
from modules import DistortionNet, segnet_sd_path, posenet_sd_path
from omega_render import decode_renderer

dither_lib = ctypes.CDLL(str(WORK / "fast_dither.so"))
dither_lib.dither_full_u8.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.c_float,
    ctypes.c_float,
]
dither_lib.dither_full_u8.restype = None


def fast_dither(T: torch.Tensor) -> torch.Tensor:
    Tc = T.clamp(0.0, 255.0).contiguous()
    out = F.interpolate(Tc, size=(874, 1164), mode="bicubic", align_corners=False).clamp(0.0, 255.0).round().to(torch.uint8).contiguous()
    dither_lib.dither_full_u8(
        ctypes.cast(Tc.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(out.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
        Tc.shape[0],
        ctypes.c_float(0.004),
        ctypes.c_float(0.004),
    )
    return out


def select_winner():
    w64 = torch.load(WORK / "omega_w64.pt", map_location="cpu", weights_only=False)
    w32 = torch.load(WORK / "omega_w32.pt", map_location="cpu", weights_only=False)
    print("\n=== Comparing W64 vs W32 on 30-frame validation ===", flush=True)
    print(f"  W64: bytes={w64['bytes']:,}, nz={w64['nz']}/{w64['n_params']}, err30={w64['err30']:.8f}, rd30={w64['rd30']:.6f}, speed={w64['render_spf']:.3f}s/f", flush=True)
    print(f"  W32: bytes={w32['bytes']:,}, nz={w32['nz']}/{w32['n_params']}, err30={w32['err30']:.8f}, rd30={w32['rd30']:.6f}, speed={w32['render_spf']:.3f}s/f", flush=True)

    # Prefer W32 if within 0.001 score points of W64 for 3.5x faster CPU inflation
    if w32["rd30"] <= w64["rd30"] + 0.001:
        winner = "w32"
    else:
        winner = "w64"
    shutil.copy2(WORK / f"omega_{winner}.bin", WORK / "omega_renderer.bin")
    shutil.copy2(WORK / f"omega_{winner}.pt", WORK / "omega_renderer.pt")
    print(f"Selected winner: {winner.upper()} -> work/omega_renderer.bin", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true", help="Compare w64 vs w32 and copy winner to omega_renderer.bin")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=600)
    ap.add_argument("--finalize", action="store_true", help="Merge chunks, compute 600f stats + Direct/Dither + Jacobian")
    args = ap.parse_args()

    torch.set_num_threads(2)

    if args.select:
        select_winner()

    blob = (WORK / "omega_renderer.bin").read_bytes()
    model = decode_renderer(blob).eval()
    ckpt = torch.load(WORK / "omega_renderer.pt", map_location="cpu", weights_only=False)
    for (n1, p1), (n2, p2) in zip(model.named_parameters(), ckpt["state_dict"].items()):
        assert n1 == n2 and torch.equal(p1.cpu(), p2.cpu()), f"Round-trip mismatch on {n1}"
    print(f"Loaded omega_renderer.bin ({len(blob):,} B): width={model.width}, dilations={model.dilations}, use_norm={model.use_norm}", flush=True)

    gt_seg = np.load(WORK / "gt_seg.npy")
    knobs = dz_motion.decode_blob((WORK / "carrier157.bin").read_bytes())

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))

    if args.end > args.start:
        s_idx, e_idx = args.start, args.end
        seg_pred = np.empty((e_idx - s_idx, 384, 512), dtype=np.uint8)
        err_per_frame = np.empty(e_idx - s_idx, dtype=np.int32)
        t_rend = 0.0
        t_seg = 0.0
        t0 = time.time()
        with torch.inference_mode():
            for s in range(s_idx, e_idx, 8):
                e = min(s + 8, e_idx)
                tb = torch.from_numpy(gt_seg[s:e]).long()
                tr0 = time.time()
                rgb = model(tb)
                tr1 = time.time()
                logits = net.segnet(rgb)
                tr2 = time.time()
                t_rend += tr1 - tr0
                t_seg += tr2 - tr1
                pred = logits.argmax(dim=1).numpy().astype(np.uint8)
                seg_pred[s - s_idx:e - s_idx] = pred
                err_per_frame[s - s_idx:e - s_idx] = (pred != gt_seg[s:e]).sum(axis=(1, 2))
                if (e - s_idx) % 80 == 0 or e == e_idx:
                    done = e - s_idx
                    print(f"  eval [{s_idx}:{e_idx}] {e}/{e_idx} ({time.time()-t0:.1f}s): chunk_err={err_per_frame[:done].sum() / (done * 384 * 512):.8f}", flush=True)

        if s_idx == 0 and e_idx == 600:
            np.save(WORK / "omega_gt_seg_pred.npy", seg_pred)
            np.save(WORK / "omega_gt_seg_err_per_frame.npy", err_per_frame)
            np.save(WORK / "omega_timing.npy", np.array([t_rend / 600.0, t_seg / 600.0]))
        else:
            np.save(WORK / f"omega_gt_seg_pred_{s_idx}_{e_idx}.npy", seg_pred)
            np.save(WORK / f"omega_gt_seg_err_{s_idx}_{e_idx}.npy", err_per_frame)
            np.save(WORK / f"omega_timing_{s_idx}_{e_idx}.npy", np.array([t_rend, t_seg, e_idx - s_idx]))

    if args.finalize:
        if (WORK / "omega_gt_seg_pred_0_300.npy").exists() and (WORK / "omega_gt_seg_pred_300_600.npy").exists():
            p1 = np.load(WORK / "omega_gt_seg_pred_0_300.npy")
            p2 = np.load(WORK / "omega_gt_seg_pred_300_600.npy")
            e1 = np.load(WORK / "omega_gt_seg_err_0_300.npy")
            e2 = np.load(WORK / "omega_gt_seg_err_300_600.npy")
            t1 = np.load(WORK / "omega_timing_0_300.npy")
            t2 = np.load(WORK / "omega_timing_300_600.npy")
            seg_pred = np.concatenate([p1, p2], axis=0)
            err_per_frame = np.concatenate([e1, e2], axis=0)
            np.save(WORK / "omega_gt_seg_pred.npy", seg_pred)
            np.save(WORK / "omega_gt_seg_err_per_frame.npy", err_per_frame)
            rend_spf = float((t1[0] + t2[0]) / 600.0)
            seg_spf = float((t1[1] + t2[1]) / 600.0)
        else:
            seg_pred = np.load(WORK / "omega_gt_seg_pred.npy")
            err_per_frame = np.load(WORK / "omega_gt_seg_err_per_frame.npy")
            tm = np.load(WORK / "omega_timing.npy")
            rend_spf, seg_spf = float(tm[0]), float(tm[1])

        tot_wrong = int(err_per_frame.sum())
        seg_err_600 = tot_wrong / (600 * 384 * 512)
        score_omega = 100.0 * seg_err_600 + 25.0 * len(blob) / 37545489.0

        # 20-frame Direct vs Dither check + 10-frame PoseNet Jacobian check
        idx20 = np.arange(0, 600, 30)
        with torch.inference_mode():
            t20 = torch.from_numpy(gt_seg[idx20]).long()
            s20 = model(t20)
            m20 = fast_dither(s20).float()
            pred_dir = net.segnet(s20).argmax(dim=1)
            pred_dit = net.segnet(F.interpolate(m20, size=(384, 512), mode="bilinear")).argmax(dim=1)
            dd_diff = int((pred_dir != pred_dit).sum().item())

            j_idx = np.arange(0, 20, 2)
            seen10 = F.interpolate(m20[j_idx], size=(384, 512), mode="bilinear")
            m10 = m20[j_idx]
            t10 = t20[j_idx]
            k10 = torch.from_numpy(knobs[idx20[j_idx]])
            sl_base = fast_dither(dz_motion.slave(seen10, t10, k10)).float()
            base_p = net.posenet(net.posenet.preprocess_input(torch.stack([sl_base, m10], dim=1)))["pose"][..., :6]
            J = np.zeros((10, 6, 9), dtype=np.float64)
            eps_arr = [1e-4] + [2e-3] * 8
            for k in range(9):
                kp = k10.clone()
                kp[:, k] += eps_arr[k]
                sl_p = fast_dither(dz_motion.slave(seen10, t10, kp)).float()
                pp = net.posenet(net.posenet.preprocess_input(torch.stack([sl_p, m10], dim=1)))["pose"][..., :6]
                J[:, :, k] = ((pp - base_p) / eps_arr[k]).numpy()
            svals = np.linalg.svd(J, compute_uv=False).mean(axis=0)

        tcm_bytes = (WORK / "gt_seg_all.tcm").stat().st_size if (WORK / "gt_seg_all.tcm").exists() else -1
        print("\n================ PHASE 1 SUMMARY ================", flush=True)
        print(f"gt_seg_all.tcm size: {tcm_bytes:,} B (rate={tcm_bytes/37545489:.8f}, 25*rate={25*tcm_bytes/37545489:.6f})", flush=True)
        print(f"renderer157 (30f baseline): 12,141 B, seg_err_30f=0.00020379, score_contrib=0.028465, speed=1.216 s/f", flush=True)
        print(f"OmegaRenderer (600f EXACT): {len(blob):,} B, seg_err_600={seg_err_600:.8f} ({tot_wrong:,} px), score_contrib={score_omega:.6f}, render_spf={rend_spf:.3f} s/f, segnet_spf={seg_spf:.3f} s/f", flush=True)
        print(f"Direct vs Dither SegNet diff (20f): {dd_diff} / {20*384*512} px", flush=True)
        print(f"PoseNet Jacobian singular values (OmegaRenderer, 10f): {[f'{v:.4f}' for v in svals]}", flush=True)
        print(f"Per-frame SegNet errors: min={err_per_frame.min()}, median={np.median(err_per_frame):.1f}, max={err_per_frame.max()}, >100 err frames={(err_per_frame>100).sum()}", flush=True)


if __name__ == "__main__":
    main()
