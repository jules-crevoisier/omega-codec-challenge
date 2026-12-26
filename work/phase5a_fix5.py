#!/usr/bin/env python3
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
from modules import DistortionNet, posenet_sd_path, segnet_sd_path
from phase2_fit_carrier import FastPoseEval
from phase2_fix_outliers import compute_ag_jac, rgb_to_yuv6_diff, slave_diff
from phase5a_fit_sparse_carrier import atomic_save_npy

PROPS_FIX5 = [
    (1e-1, 1.0),
    (1e-2, 1.0),
    (1e-3, 1.0),
    (1e-4, 1.0),
    (1e-2, 0.3),
    (1e-3, 0.25),
    (1e-4, 0.25),
    (1e-5, 1.0),
]


def main():
    t0 = time.time()
    torch.set_num_threads(2)

    x_sparse = np.load(WORK / "knobs_rdo_sparse_600.npy").astype(np.float64)
    x_9k = np.load(WORK / "knobs_rdo_9k_600.npy").astype(np.float64)
    p9 = np.load(WORK / "pose_p_rdo_9k_600.npy").astype(np.float64)
    x_opt_old = np.load(WORK / "knobs_opt_600.npy").astype(np.float64)
    gt_pose = np.load(WORK / "gt_pose.npy").astype(np.float64)
    tok_rdo = np.load(WORK / "tok_rdo_600.npy")
    sem_mm = np.memmap(WORK / "sem_rdo_600.f16", mode="r", dtype=np.float16, shape=(600, 3, 384, 512))

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    posenet = net.posenet.eval()
    for p in posenet.parameters():
        p.requires_grad_(False)
    ev_exact = FastPoseEval(net, sem_mm, tok_rdo)

    mse_all = np.mean((p9 - gt_pose) ** 2, axis=1)
    bad_idx = np.where(mse_all > 1e-7)[0]
    print(f"Fix5 Start ({len(bad_idx)} frames > 1e-7): {bad_idx.tolist()} | 600f MSE={mse_all.mean():.8e}", flush=True)
    if len(bad_idx) == 0:
        return

    p_cur_bad = ev_exact.eval_subset(bad_idx, x_sparse[bad_idx], batch_size=8).astype(np.float64)
    init_mse = np.mean((p_cur_bad - gt_pose[bad_idx]) ** 2, axis=1)

    x_best = x_sparse.copy()
    p_best = p9.copy()
    mse_best = mse_all.copy()
    for k, gf in enumerate(bad_idx):
        p_best[gf] = p_cur_bad[k]
        mse_best[gf] = float(init_mse[k])

    # Build 3 multi-start initializations per outlier frame
    rng = np.random.default_rng(777)
    starts = []
    item_frames = []
    for gf in bad_idx:
        gf_i = int(gf)
        starts.append(x_sparse[gf_i].copy())
        item_frames.append(gf_i)
        starts.append(x_opt_old[gf_i].copy())
        item_frames.append(gf_i)
        starts.append(x_sparse[gf_i] + rng.normal(0.0, 0.08, size=9))
        item_frames.append(gf_i)

    M = len(starts)
    item_frames_arr = np.array(item_frames, dtype=np.int64)
    x0_t = torch.tensor(np.array(starts, dtype=np.float32), dtype=torch.float32)

    sem_b = torch.from_numpy(np.asarray(sem_mm[item_frames_arr], dtype=np.float32)).clamp(0.0, 255.0)
    tok_b = torch.from_numpy(tok_rdo[item_frames_arr]).long()
    hood_b, top_b = dz_motion.hood_of(tok_b)
    mr_b = dz_motion.road_mask(tok_b)
    softA_b = dz_motion.soften(sem_b, 1)
    gt_b = torch.from_numpy(gt_pose[item_frames_arr].astype(np.float32))
    u_grid, v_grid = dz_motion.pixel_grid(torch.device("cpu"))
    rho_grid = ((v_grid - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)

    scale = torch.tensor([0.15, 0.15, 0.25, 0.25, 0.25, 0.15, 0.25, 0.15, 0.25], dtype=torch.float32)[None, :]
    u_param = torch.zeros((M, 9), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([u_param], lr=0.12, eps=1e-12)
    n_steps = 35
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=0.005)

    print(f"Running 35 Adam steps on M={M} multi-start trajectories...", flush=True)
    for step in range(1, n_steps + 1):
        opt.zero_grad()
        kn_t = x0_t + scale * u_param
        sl_b = slave_diff(sem_b, softA_b, hood_b, top_b, mr_b, kn_t, u_grid, v_grid, rho_grid)
        pair = torch.stack([sl_b, sem_b], dim=1)
        yuv = einops.rearrange(rgb_to_yuv6_diff(pair.reshape(-1, 3, 384, 512)), "(b t) c h w -> b (t c) h w", b=M, t=2, c=6)
        pred = posenet(yuv)["pose"][..., :6]
        per_mse = (pred - gt_b).pow(2).mean(dim=1)
        loss = per_mse.sum() + 1e-10 * (kn_t[:, 6:9] ** 2).sum()
        loss.backward()

        with torch.no_grad():
            kn_np = kn_t.detach().numpy().astype(np.float64)
            pred_np = pred.detach().numpy().astype(np.float64)
            pm_np = per_mse.detach().numpy()
            for j, gf_i in enumerate(item_frames):
                if pm_np[j] < mse_best[gf_i]:
                    mse_best[gf_i] = float(pm_np[j])
                    x_best[gf_i] = kn_np[j]
                    p_best[gf_i] = pred_np[j]

        opt.step()
        sched.step()

        n_above = sum(1 for gf_i in bad_idx if mse_best[gf_i] >= 3e-8)
        if step % 5 == 0 or step == n_steps or n_above == 0:
            bad_max = max(float(mse_best[gf_i]) for gf_i in bad_idx)
            print(f"  [Adam step {step:2d}/{n_steps}] ({time.time()-t0:.1f}s): >=3e-8={n_above}/{len(bad_idx)}, bad_max={bad_max:.3e}", flush=True)
        if n_above == 0:
            break

    # Sync exact NCHW predictions after Adam
    p_sync = ev_exact.eval_subset(bad_idx, x_best[bad_idx], batch_size=8).astype(np.float64)
    m_sync = np.mean((p_sync - gt_pose[bad_idx]) ** 2, axis=1)
    for k, gf in enumerate(bad_idx):
        p_best[gf] = p_sync[k]
        mse_best[gf] = float(m_sync[k])

    # Exact 9-knob AGLM polish phase
    rem = np.array([int(gf) for gf in bad_idx if mse_best[int(gf)] > 3e-8], dtype=np.int64)
    for it in range(1, 7):
        if len(rem) == 0:
            break
        p_cur, J_ag = compute_ag_jac(posenet, sem_mm, tok_rdo, rem, x_best[rem], u_grid, v_grid, rho_grid, batch_size=8)
        p_ref = p_cur.astype(np.float64).copy()
        for lam, alpha in PROPS_FIX5:
            sl = np.where(mse_best[rem] > 3e-8)[0]
            if len(sl) == 0:
                break
            sub = rem[sl]
            r = (p_ref[sl] - gt_pose[sub]).astype(np.float64)
            dx = np.zeros((len(sub), 9), dtype=np.float64)
            for k, loc_i in enumerate(sl):
                Jt = J_ag[loc_i].astype(np.float64)
                d = -np.linalg.solve(Jt.T @ Jt + lam * np.eye(9), Jt.T @ r[k])
                md = float(np.abs(d).max())
                if md > 0.10:
                    d *= 0.10 / md
                dx[k] = d
            xt = x_best[sub] + alpha * dx
            pt = ev_exact.eval_subset(sub, xt, batch_size=8).astype(np.float64)
            mt = np.mean((pt - gt_pose[sub]) ** 2, axis=1)
            b = mt < mse_best[sub]
            if b.any():
                w = sub[b]
                x_best[w] = xt[b]
                p_best[w] = pt[b]
                mse_best[w] = mt[b]
                p_ref[sl[b]] = pt[b]

        rem = np.array([int(gf) for gf in rem if mse_best[int(gf)] > 3e-8], dtype=np.int64)
        bad_max = max(float(mse_best[int(gf)]) for gf in bad_idx)
        print(f"  [AGLM it {it}/6] ({time.time()-t0:.1f}s): >3e-8={len(rem)}/{len(bad_idx)}, bad_max={bad_max:.3e}", flush=True)

    # Commit strictly improved frames only (keep all 218 sparsified 6k frames untouched)
    print("\n=== Fix5 Per-Frame Results ===", flush=True)
    n_improved = 0
    for k, gf in enumerate(bad_idx):
        gf_i = int(gf)
        before = float(init_mse[k])
        after = float(mse_best[gf_i])
        improved = after < before
        if improved:
            x_sparse[gf_i] = x_best[gf_i]
            x_9k[gf_i] = x_best[gf_i]
            p9[gf_i] = p_best[gf_i]
            n_improved += 1
        print(f"  f={gf_i:3d}: {before:.3e} -> {after:.3e} ({'UPDATED' if improved else 'KEPT'})", flush=True)

    if n_improved > 0:
        atomic_save_npy(WORK / "knobs_rdo_sparse_600.npy", x_sparse.astype(np.float32))
        atomic_save_npy(WORK / "knobs_rdo_9k_600.npy", x_9k.astype(np.float32))
        atomic_save_npy(WORK / "pose_p_rdo_9k_600.npy", p9.astype(np.float32))

    mse_final = np.mean((p9 - gt_pose) ** 2, axis=1)
    n_gt_1e7 = int((mse_final > 1e-7).sum())
    print(
        f"\nFIX5 DONE in {time.time()-t0:.1f}s ({n_improved}/{len(bad_idx)} updated): "
        f"600f pose_p_rdo_9k_600 MSE={mse_final.mean():.8e} (sqrt={np.sqrt(10*mse_final.mean()):.6f}), "
        f"median={np.median(mse_final):.4e}, max={mse_final.max():.4e}, >1e-7={n_gt_1e7}",
        flush=True,
    )


if __name__ == "__main__":
    main()
