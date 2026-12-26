#!/usr/bin/env python3
import argparse
import sys
import time
from pathlib import Path
import einops
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
WORK = REPO / "work"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REPO / "work/ref_pr158"))

import dz_motion
from frame_utils import rgb_to_yuv6
from modules import DistortionNet, segnet_sd_path, posenet_sd_path


class FastPoseEval:
    def __init__(self, net, sem_mm, gt_seg: np.ndarray):
        self.posenet = net.posenet.eval()
        self.sem_mm = sem_mm
        self.gt_seg = gt_seg

    @torch.inference_mode()
    def eval_subset(self, indices: np.ndarray, knobs_sub: np.ndarray, batch_size: int = 16) -> np.ndarray:
        N = len(indices)
        out = np.empty((N, 6), dtype=np.float32)
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            idx = indices[s:e]
            B = e - s
            sem_b = torch.from_numpy(np.asarray(self.sem_mm[idx], dtype=np.float32)).clamp(0.0, 255.0)
            tok_b = torch.from_numpy(self.gt_seg[idx]).long()
            kn_b = torch.from_numpy(knobs_sub[s:e].astype(np.float32))
            sl_b = dz_motion.slave(sem_b, tok_b, kn_b).clamp(0.0, 255.0)
            pair = torch.stack([sl_b, sem_b], dim=1)  # (B, 2, 3, 384, 512)
            yuv = einops.rearrange(rgb_to_yuv6(pair.reshape(-1, 3, 384, 512)), "(b t) c h w -> b (t c) h w", b=B, t=2, c=6)
            out[s:e] = self.posenet(yuv)["pose"][..., :6].numpy()
        return out

    @torch.inference_mode()
    def eval_jacobian_subset(self, indices: np.ndarray, knobs_sub: np.ndarray, eps_arr: list, batch_size: int = 16):
        N = len(indices)
        p0 = np.empty((N, 6), dtype=np.float32)
        J = np.empty((N, 6, 9), dtype=np.float32)
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            idx = indices[s:e]
            B = e - s
            sem_b = torch.from_numpy(np.asarray(self.sem_mm[idx], dtype=np.float32)).clamp(0.0, 255.0)
            tok_b = torch.from_numpy(self.gt_seg[idx]).long()
            hood, top = dz_motion.hood_of(tok_b)
            mr = dz_motion.road_mask(tok_b)
            softA = dz_motion.soften(sem_b, 1)

            def run_k(kn_t):
                flow = dz_motion.layer_flow(mr, kn_t)
                u, v = dz_motion.pixel_grid(sem_b.device)
                rho = ((v - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)
                z = (1.0 + kn_t[:, 0, None, None] * rho[None]).clamp_min(0.001)
                um = (u[None] - dz_motion.CX) / z + dz_motion.CX + flow[..., 0]
                vm = torch.minimum((v[None] - dz_motion.V0) / z + dz_motion.V0 + flow[..., 1], top[:, None, :])
                grid = torch.stack([um / dz_motion.EW * 2 - 1, vm / dz_motion.EH * 2 - 1], -1)
                samp = torch.nn.functional.grid_sample(softA, grid, mode="bilinear", padding_mode="border", align_corners=False)
                sl = (hood * sem_b + (1.0 - hood) * samp).clamp(0.0, 255.0)
                pair = torch.stack([sl, sem_b], dim=1)
                yuv = einops.rearrange(rgb_to_yuv6(pair.reshape(-1, 3, 384, 512)), "(b t) c h w -> b (t c) h w", b=B, t=2, c=6)
                return self.posenet(yuv)["pose"][..., :6].numpy()

            k0 = torch.from_numpy(knobs_sub[s:e].astype(np.float32))
            p_base = run_k(k0)
            p0[s:e] = p_base
            for k in range(9):
                kp = k0.clone()
                kp[:, k] += eps_arr[k]
                pp = run_k(kp)
                J[s:e, :, k] = (pp - p_base) / eps_arr[k]
        return p0, J


def open_mm(path: Path, dtype, shape):
    expected = int(np.prod(shape)) * np.dtype(dtype).itemsize
    mode = "r+" if path.exists() and path.stat().st_size == expected else "w+"
    return np.memmap(path, mode=mode, dtype=dtype, shape=shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["jacobian", "solve", "polish", "all"], default="all")
    ap.add_argument("--j-start", type=int, default=0)
    ap.add_argument("--j-end", type=int, default=600)
    args = ap.parse_args()

    torch.set_num_threads(2)
    gt_seg = np.load(WORK / "gt_seg.npy")
    gt_pose = np.load(WORK / "gt_pose.npy")
    sem_mm = np.memmap(WORK / "sem_gt_600.f16", mode="r", dtype=np.float16, shape=(600, 3, 384, 512))
    knobs_init = dz_motion.decode_blob((WORK / "carrier157.bin").read_bytes())

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    evaluator = FastPoseEval(net, sem_mm, gt_seg)
    eps_arr = [1e-4] + [2e-3] * 8
    all_idx = np.arange(600)

    if args.stage in ("jacobian", "all"):
        js, je = args.j_start, args.j_end
        print(f"=== Phase 2 Step C.1 (jacobian [{js}:{je}]): Computing 6x9 PoseNet Jacobians ===", flush=True)
        t0 = time.time()
        p0 = open_mm(WORK / "pose_p0_init.f32", np.float32, (600, 6))
        J = open_mm(WORK / "pose_J_init.f32", np.float32, (600, 6, 9))
        for s in range(js, je, 100):
            e = min(s + 100, je)
            ps, Js = evaluator.eval_jacobian_subset(all_idx[s:e], knobs_init[s:e], eps_arr, batch_size=16)
            p0[s:e] = ps
            J[s:e] = Js
            print(f"  jacobian {e:3d}/{je} ({time.time()-t0:.1f}s) | chunk MSE={np.mean((p0[js:e]-gt_pose[js:e])**2):.8e}", flush=True)
        p0.flush()
        J.flush()
        if je == 600:
            p0_arr = np.asarray(p0[:], dtype=np.float32)
            J_arr = np.asarray(J[:], dtype=np.float32)
            init_mse = float(np.mean((p0_arr - gt_pose) ** 2))
            print(f"Initial 600f PoseNet MSE (gt_seg + carrier157): {init_mse:.8e} (sqrt(10*mse)={np.sqrt(10*init_mse):.6f})", flush=True)
            np.save(WORK / "pose_p0_init.npy", p0_arr)
            np.save(WORK / "pose_J_init.npy", J_arr)

    if args.stage in ("solve", "all"):
        print("\n=== Phase 2 Step C.1 (solve): Damped Gauss-Newton over 600 frames ===", flush=True)
        x = knobs_init.copy().astype(np.float64)
        p_cur = np.load(WORK / "pose_p0_init.npy")
        J = np.load(WORK / "pose_J_init.npy").astype(np.float64)
        mse_cur = np.mean((p_cur - gt_pose) ** 2, axis=1)
        print(f"Start MSE: mean={mse_cur.mean():.8e}, max={mse_cur.max():.8e}", flush=True)

        t0 = time.time()
        reg_diag = np.array([0, 0, 0, 0, 0, 0, 1e-6, 1e-6, 1e-6], dtype=np.float64)
        for it in range(5):
            active = np.where(mse_cur > 1e-9)[0]
            if len(active) == 0:
                break
            r = (p_cur - gt_pose).astype(np.float64)
            dx = np.zeros_like(x)
            for t in active:
                Jt = J[t]
                H = Jt.T @ Jt + 1e-4 * np.eye(9) + np.diag(reg_diag)
                rhs = -(Jt.T @ r[t]) - reg_diag * x[t]
                dx[t] = np.linalg.solve(H, rhs)
            dx[:, 0] = np.clip(dx[:, 0], -0.15, 0.15)
            dx[:, 1:] = np.clip(dx[:, 1:], -0.35, 0.35)

            accepted = np.zeros(len(active), dtype=bool)
            for alpha in (1.0, 0.5, 0.25):
                rem_pos = np.where(~accepted)[0]
                if len(rem_pos) == 0:
                    break
                rem = active[rem_pos]
                x_try = x[rem] + alpha * dx[rem]
                p_try = evaluator.eval_subset(rem, x_try, batch_size=16)
                mse_try = np.mean((p_try - gt_pose[rem]) ** 2, axis=1)
                better = mse_try < mse_cur[rem]
                if better.any():
                    win_pos = rem_pos[better]
                    win_idx = active[win_pos]
                    x[win_idx] = x_try[better]
                    p_cur[win_idx] = p_try[better]
                    mse_cur[win_idx] = mse_try[better]
                    accepted[win_pos] = True
            print(f"  GN iter {it+1}/5 ({time.time()-t0:.1f}s): active={len(active)}, accepted={int(accepted.sum())} | MSE mean={mse_cur.mean():.8e} (sqrt={np.sqrt(10*mse_cur.mean()):.6f}), >1e-7: {(mse_cur>1e-7).sum()}", flush=True)

        np.save(WORK / "knobs_opt_600.npy", x.astype(np.float32))
        np.save(WORK / "pose_p_cur_600.npy", p_cur.astype(np.float32))
        np.save(WORK / "pose_J_opt_600.npy", J.astype(np.float32))
        print(f"Saved solve checkpoint: MSE mean={mse_cur.mean():.8e}, max={mse_cur.max():.8e}", flush=True)

    if args.stage in ("polish", "all"):
        print("\n=== Phase 2 Step C.1 (polish): Worst-60 GN + Moved-120 Jacobian Refresh ===", flush=True)
        x = np.load(WORK / "knobs_opt_600.npy").astype(np.float64)
        p_cur = np.load(WORK / "pose_p_cur_600.npy")
        J = np.load(WORK / "pose_J_opt_600.npy").astype(np.float64)
        mse_cur = np.mean((p_cur - gt_pose) ** 2, axis=1)

        worst = np.argsort(mse_cur)[-60:]
        print(f"Refining worst 60 frames (worst MSE before={mse_cur[worst].max():.8e})...", flush=True)
        p_w, J_w = evaluator.eval_jacobian_subset(worst, x[worst], eps_arr, batch_size=16)
        J[worst] = J_w
        p_cur[worst] = p_w
        mse_cur[worst] = np.mean((p_w - gt_pose[worst]) ** 2, axis=1)

        for it in range(4):
            r = (p_cur[worst] - gt_pose[worst]).astype(np.float64)
            dx_w = np.zeros((len(worst), 9), dtype=np.float64)
            for i, t in enumerate(worst):
                Jt = J[t]
                H = Jt.T @ Jt + 1e-5 * np.eye(9)
                dx_w[i] = -np.linalg.solve(H, Jt.T @ r[i])
            dx_w[:, 0] = np.clip(dx_w[:, 0], -0.1, 0.1)
            dx_w[:, 1:] = np.clip(dx_w[:, 1:], -0.25, 0.25)
            accepted = np.zeros(len(worst), dtype=bool)
            for alpha in (1.0, 0.5, 0.25):
                rem_pos = np.where(~accepted)[0]
                if len(rem_pos) == 0:
                    break
                f_idx = worst[rem_pos]
                x_try = x[f_idx] + alpha * dx_w[rem_pos]
                p_try = evaluator.eval_subset(f_idx, x_try, batch_size=16)
                mse_try = np.mean((p_try - gt_pose[f_idx]) ** 2, axis=1)
                better = mse_try < mse_cur[f_idx]
                if better.any():
                    win_pos = rem_pos[better]
                    f_win = worst[win_pos]
                    x[f_win] = x_try[better]
                    p_cur[f_win] = p_try[better]
                    mse_cur[f_win] = mse_try[better]
                    accepted[win_pos] = True
            print(f"  Worst-60 GN iter {it+1}/4: MSE600 mean={mse_cur.mean():.8e}, worst60_max={mse_cur[worst].max():.8e}", flush=True)

        moved = np.argsort(np.linalg.norm(x - knobs_init, axis=1))[-120:]
        _, J_m = evaluator.eval_jacobian_subset(moved, x[moved], eps_arr, batch_size=16)
        J[moved] = J_m

        final_mse = float(mse_cur.mean())
        print(f"\nFINAL Continuous 600f PoseNet MSE: {final_mse:.8e} (sqrt(10*mse)={np.sqrt(10*final_mse):.6f}), median={np.median(mse_cur):.8e}, max={mse_cur.max():.8e}", flush=True)
        np.save(WORK / "knobs_opt_600.npy", x.astype(np.float32))
        np.save(WORK / "pose_J_opt_600.npy", J.astype(np.float32))


if __name__ == "__main__":
    main()
