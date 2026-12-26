#!/usr/bin/env python3
import argparse
import sys
import time
from pathlib import Path
import einops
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
from phase2_fit_carrier import FastPoseEval


def rgb_to_yuv6_diff(rgb_chw: torch.Tensor) -> torch.Tensor:
    H, W = rgb_chw.shape[-2], rgb_chw.shape[-1]
    H2, W2 = H // 2, W // 2
    rgb = rgb_chw[..., :, :2 * H2, :2 * W2]
    R = rgb[..., 0, :, :]
    G = rgb[..., 1, :, :]
    B = rgb[..., 2, :, :]
    Y = (R * 0.299 + G * 0.587 + B * 0.114).clamp(0.0, 255.0)
    U = ((B - Y) / 1.772 + 128.0).clamp(0.0, 255.0)
    V = ((R - Y) / 1.402 + 128.0).clamp(0.0, 255.0)
    U_sub = (U[..., 0::2, 0::2] + U[..., 1::2, 0::2] + U[..., 0::2, 1::2] + U[..., 1::2, 1::2]) * 0.25
    V_sub = (V[..., 0::2, 0::2] + V[..., 1::2, 0::2] + V[..., 0::2, 1::2] + V[..., 1::2, 1::2]) * 0.25
    y00 = Y[..., 0::2, 0::2]
    y10 = Y[..., 1::2, 0::2]
    y01 = Y[..., 0::2, 1::2]
    y11 = Y[..., 1::2, 1::2]
    return torch.stack([y00, y10, y01, y11, U_sub, V_sub], dim=-3)


def slave_diff(sem_b, softA_b, hood_b, top_b, mr_b, kn_t, u_grid, v_grid, rho_grid):
    du = (u_grid - dz_motion.CX)[None]
    dv = (v_grid - dz_motion.V0)[None]
    ms = 1.0 - mr_b
    shear = dv.clamp_min(0.0) / 50.0
    k = lambda i: kn_t[:, i, None, None]
    fu = -k(1) * dv / 100.0 + ms * (k(2) + k(8) * du / 100.0) + mr_b * (k(4) + k(6) * shear)
    fv = k(1) * du / 100.0 + ms * (k(3) + k(8) * dv / 100.0) + mr_b * (k(5) + k(7) * shear)
    flow = dz_motion.UNIT * torch.stack([fu, fv], -1)
    z = (1.0 + kn_t[:, 0, None, None] * rho_grid[None]).clamp_min(0.001)
    um = (u_grid[None] - dz_motion.CX) / z + dz_motion.CX + flow[..., 0]
    vm = torch.minimum((v_grid[None] - dz_motion.V0) / z + dz_motion.V0 + flow[..., 1], top_b[:, None, :])
    grid = torch.stack([um / dz_motion.EW * 2 - 1, vm / dz_motion.EH * 2 - 1], -1)
    s = F.grid_sample(softA_b, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return (hood_b * sem_b + (1.0 - hood_b) * s).clamp(0.0, 255.0)


def compute_ag_jac(posenet, sem_mm, gt_seg: np.ndarray, indices: np.ndarray, knobs_sub: np.ndarray, u_grid, v_grid, rho_grid, batch_size: int = 8):
    N = len(indices)
    p_out = np.empty((N, 6), dtype=np.float32)
    J_out = np.empty((N, 6, 9), dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        idx = indices[s:e]
        B = e - s
        sem_b = torch.from_numpy(np.asarray(sem_mm[idx], dtype=np.float32)).clamp(0.0, 255.0)
        tok_b = torch.from_numpy(gt_seg[idx]).long()
        hood_b, top_b = dz_motion.hood_of(tok_b)
        mr_b = dz_motion.road_mask(tok_b)
        softA_b = dz_motion.soften(sem_b, 1)
        kn_t = torch.tensor(knobs_sub[s:e], dtype=torch.float32, requires_grad=True)
        sl_b = slave_diff(sem_b, softA_b, hood_b, top_b, mr_b, kn_t, u_grid, v_grid, rho_grid)
        pair = torch.stack([sl_b, sem_b], dim=1)
        yuv = einops.rearrange(rgb_to_yuv6_diff(pair.reshape(-1, 3, 384, 512)), "(b t) c h w -> b (t c) h w", b=B, t=2, c=6)
        pred = posenet(yuv)["pose"][..., :6]
        p_out[s:e] = pred.detach().numpy()
        for c in range(6):
            g = torch.autograd.grad(pred[:, c].sum(), kn_t, retain_graph=(c < 5))[0].numpy()
            J_out[s:e, c, :] = g
    return p_out, J_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["adam", "refresh", "aglm", "all"], default="all")
    ap.add_argument("--thresh", type=float, default=2e-7)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--max_iters", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(2)
    gt_seg = np.load(WORK / "gt_seg.npy")
    gt_pose = np.load(WORK / "gt_pose.npy")
    sem_mm = np.memmap(WORK / "sem_gt_600.f16", mode="r", dtype=np.float16, shape=(600, 3, 384, 512))
    x_best = np.load(WORK / "knobs_opt_600.npy").astype(np.float64)
    p_best = np.load(WORK / "pose_p_opt_600.npy").astype(np.float32)
    J = np.load(WORK / "pose_J_opt_600.npy").astype(np.float32)
    mse_best = np.mean((p_best - gt_pose) ** 2, axis=1)

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    posenet = net.posenet.eval()
    for p in posenet.parameters():
        p.requires_grad_(False)

    act_idx = np.where(mse_best > args.thresh)[0]
    print(f"Start 600f PoseNet MSE={mse_best.mean():.8e}, max={mse_best.max():.8e} | active (>{args.thresh:.1e}): {len(act_idx)} frames", flush=True)

    if args.phase in ("adam", "all") and len(act_idx) > 0:
        u_grid, v_grid = dz_motion.pixel_grid(torch.device("cpu"))
        rho_grid = ((v_grid - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)

        sem_act = torch.from_numpy(np.asarray(sem_mm[act_idx], dtype=np.float32)).clamp(0.0, 255.0)
        tok_act = torch.from_numpy(gt_seg[act_idx]).long()
        hood_act, top_act = dz_motion.hood_of(tok_act)
        mr_act = dz_motion.road_mask(tok_act)
        softA_act = dz_motion.soften(sem_act, 1)
        gt_act = torch.from_numpy(gt_pose[act_idx])
        x0_act = torch.from_numpy(x_best[act_idx].astype(np.float32))
        scale = torch.tensor([0.15, 0.15, 0.25, 0.25, 0.25, 0.15, 0.25, 0.15, 0.25], dtype=torch.float32)[None, :]

        n_act = len(act_idx)
        u_param = torch.zeros((n_act, 9), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([u_param], lr=args.lr, eps=1e-12)
        n_steps = args.steps
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=args.lr * 0.05)
        still = np.arange(n_act)

        t0 = time.time()
        for step in range(1, n_steps + 1):
            opt.zero_grad()
            for s in range(0, len(still), 16):
                loc = still[s:s + 16]
                loc_t = torch.from_numpy(loc).long()
                B = len(loc)
                kn_t = x0_act[loc_t] + scale * u_param[loc_t]
                sl_b = slave_diff(sem_act[loc_t], softA_act[loc_t], hood_act[loc_t], top_act[loc_t], mr_act[loc_t], kn_t, u_grid, v_grid, rho_grid)
                pair = torch.stack([sl_b, sem_act[loc_t]], dim=1)
                yuv = einops.rearrange(rgb_to_yuv6_diff(pair.reshape(-1, 3, 384, 512)), "(b t) c h w -> b (t c) h w", b=B, t=2, c=6)
                pred = posenet(yuv)["pose"][..., :6]
                per_mse = (pred - gt_act[loc_t]).pow(2).mean(dim=1)
                loss = per_mse.sum() + 1e-10 * (kn_t[:, 6:9] ** 2).sum()
                loss.backward()

                with torch.no_grad():
                    kn_np = kn_t.detach().numpy().astype(np.float64)
                    pred_np = pred.detach().numpy()
                    pm_np = per_mse.detach().numpy()
                    for j, ai in enumerate(loc):
                        f_id = int(act_idx[ai])
                        if pm_np[j] < mse_best[f_id]:
                            mse_best[f_id] = float(pm_np[j])
                            x_best[f_id] = kn_np[j]
                            p_best[f_id] = pred_np[j]
            opt.step()
            sched.step()

            still = np.array([ai for ai in range(n_act) if mse_best[int(act_idx[ai])] >= 3e-8], dtype=np.int64)
            if step % 2 == 0 or step == n_steps or len(still) == 0:
                np.save(WORK / "knobs_opt_600.npy", x_best.astype(np.float32))
                np.save(WORK / "pose_p_opt_600.npy", p_best.astype(np.float32))
                print(f"  Adam step {step:2d}/{n_steps} ({time.time()-t0:.1f}s): still_active={len(still):3d} | 600f MSE={mse_best.mean():.8e} (sqrt={np.sqrt(10*mse_best.mean()):.6f}), max={mse_best.max():.8e}", flush=True)
            if len(still) == 0:
                break

        # Record union of updated frames for refresh
        upd_path = WORK / "outlier_updated_idx.npy"
        if upd_path.exists():
            act_union = np.unique(np.concatenate([np.load(upd_path), act_idx]))
        else:
            act_union = act_idx
        np.save(upd_path, act_union)

    if args.phase in ("refresh", "all"):
        upd_path = WORK / "outlier_updated_idx.npy"
        upd_idx = np.load(upd_path) if upd_path.exists() else np.arange(600)
        evaluator = FastPoseEval(net, sem_mm, gt_seg)
        eps_arr = [1e-3] + [2e-3] * 8
        print(f"\nRefreshing exact Jacobians on {len(upd_idx)} updated frames...", flush=True)
        t_j = time.time()
        p_ref, J_ref = evaluator.eval_jacobian_subset(upd_idx, x_best[upd_idx], eps_arr, batch_size=16)
        J[upd_idx] = J_ref
        p_best[upd_idx] = p_ref
        mse_best[upd_idx] = np.mean((p_ref - gt_pose[upd_idx]) ** 2, axis=1)
        print(f"Jacobian refresh done ({time.time()-t_j:.1f}s) | 600f MSE={mse_best.mean():.8e}, max={mse_best.max():.8e}, >2e-7: {(mse_best>2e-7).sum()}", flush=True)

        for outer in range(4):
            rem = np.where(mse_best > 2e-7)[0]
            if len(rem) == 0:
                break
            if outer > 0:
                t_r = time.time()
                p_r, J_r = evaluator.eval_jacobian_subset(rem, x_best[rem], eps_arr, batch_size=16)
                J[rem] = J_r
                p_best[rem] = p_r
                mse_best[rem] = np.mean((p_r - gt_pose[rem]) ** 2, axis=1)
            print(f"LM outer {outer+1}/4 on {len(rem)} frames > 2e-7...", flush=True)
            for lam in (1e-2, 1e-3, 1e-4):
                r = (p_best[rem] - gt_pose[rem]).astype(np.float64)
                dx = np.zeros((len(rem), 9), dtype=np.float64)
                for i, t in enumerate(rem):
                    Jt = J[t].astype(np.float64)
                    H = Jt.T @ Jt + lam * np.eye(9)
                    dx[i] = -np.linalg.solve(H, Jt.T @ r[i])
                dx = np.clip(dx, -0.15, 0.15)
                for alpha in (1.0, 0.5, 0.25, 0.1):
                    x_try = x_best[rem] + alpha * dx
                    p_try = evaluator.eval_subset(rem, x_try, batch_size=16)
                    m_try = np.mean((p_try - gt_pose[rem]) ** 2, axis=1)
                    better = m_try < mse_best[rem]
                    if better.any():
                        w = rem[better]
                        x_best[w] = x_try[better]
                        p_best[w] = p_try[better]
                        mse_best[w] = m_try[better]
            np.save(WORK / "knobs_opt_600.npy", x_best.astype(np.float32))
            np.save(WORK / "pose_p_opt_600.npy", p_best.astype(np.float32))
            np.save(WORK / "pose_J_opt_600.npy", J.astype(np.float32))
            print(f"  After LM {outer+1}: 600f MSE={mse_best.mean():.8e} (sqrt={np.sqrt(10*mse_best.mean()):.6f}), max={mse_best.max():.8e}, >2e-7: {(mse_best>2e-7).sum()}", flush=True)

        # Final Jacobian sync on any moved frames from outer > 0
        rem_sync = np.where(mse_best > 2e-7)[0]
        if len(upd_idx) > 0:
            np.save(WORK / "knobs_opt_600.npy", x_best.astype(np.float32))
            np.save(WORK / "pose_p_opt_600.npy", p_best.astype(np.float32))
            np.save(WORK / "pose_J_opt_600.npy", J.astype(np.float32))
        print(f"\nFINAL 600f Continuous PoseNet MSE: {mse_best.mean():.8e} (sqrt(10*mse)={np.sqrt(10*mse_best.mean()):.6f}), median={np.median(mse_best):.8e}, max={mse_best.max():.8e}", flush=True)

    if args.phase == "aglm":
        u_grid, v_grid = dz_motion.pixel_grid(torch.device("cpu"))
        rho_grid = ((v_grid - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)
        evaluator = FastPoseEval(net, sem_mm, gt_seg)
        init_rem = np.where(mse_best > args.thresh)[0]
        init_set = set(init_rem.tolist())
        rem = init_rem.copy()
        dirty_jac = np.zeros(600, dtype=bool)
        proposals = [
            (1.0, 1.0),
            (1e-1, 1.0), (1e-1, 0.3), (1e-1, 0.1),
            (1e-2, 1.0), (1e-2, 0.3), (1e-2, 0.1),
            (1e-3, 1.0), (1e-3, 0.25), (1e-3, 0.05),
            (1e-4, 1.0), (1e-4, 0.03),
        ]
        t0 = time.time()

        for it in range(1, args.max_iters + 1):
            if len(rem) == 0:
                break
            p_cur, J_ag = compute_ag_jac(posenet, sem_mm, gt_seg, rem, x_best[rem], u_grid, v_grid, rho_grid, batch_size=8)
            J[rem] = J_ag
            p_best[rem] = p_cur
            mse_best[rem] = np.mean((p_cur - gt_pose[rem]) ** 2, axis=1)
            dirty_jac[rem] = False

            for lam, alpha in proposals:
                r = (p_best[rem] - gt_pose[rem]).astype(np.float64)
                dx = np.zeros((len(rem), 9), dtype=np.float64)
                for i, f in enumerate(rem):
                    Jt = J[f].astype(np.float64)
                    d = -np.linalg.solve(Jt.T @ Jt + lam * np.eye(9), Jt.T @ r[i])
                    m = float(np.abs(d).max())
                    if m > 0.05:
                        d *= 0.05 / m
                    dx[i] = d
                x_try = x_best[rem] + alpha * dx
                p_try = evaluator.eval_subset(rem, x_try, batch_size=16)
                m_try = np.mean((p_try - gt_pose[rem]) ** 2, axis=1)
                better = m_try < mse_best[rem]
                if better.any():
                    w = rem[better]
                    x_best[w] = x_try[better]
                    p_best[w] = p_try[better]
                    mse_best[w] = m_try[better]
                    dirty_jac[w] = True

            np.save(WORK / "knobs_opt_600.npy", x_best.astype(np.float32))
            np.save(WORK / "pose_p_opt_600.npy", p_best.astype(np.float32))
            np.save(WORK / "pose_J_opt_600.npy", J.astype(np.float32))
            print(
                f"  AGLM it {it}/{args.max_iters} ({time.time()-t0:.1f}s, active={len(rem):3d}): "
                f"600f MSE={mse_best.mean():.8e} (sqrt={np.sqrt(10*mse_best.mean()):.6f}), "
                f"max={mse_best.max():.8e}, >2e-7={(mse_best>2e-7).sum()}, >1e-7={(mse_best>1e-7).sum()}",
                flush=True,
            )
            rem = np.array(
                [f for f in range(600) if (mse_best[f] > 2e-8 and f in init_set) or (mse_best[f] > args.thresh)],
                dtype=np.int64,
            )

        stub = np.where(mse_best > 5e-6)[0]
        if len(stub) > 0:
            print(f"\nStubborn-frame 4-start restart on {len(stub)} frames (>5e-6): {stub.tolist()}", flush=True)
            rng = np.random.default_rng(0)
            med_x = np.median(x_best, axis=0).astype(np.float64)
            med_x[6:9] = 0.0
            clean_inits = []
            for f in stub:
                cands = [med_x.copy()]
                if f - 1 >= 0:
                    c = x_best[f - 1].copy()
                    c[6:9] = 0.0
                    cands.append(c)
                if f + 1 < 600:
                    c = x_best[f + 1].copy()
                    c[6:9] = 0.0
                    cands.append(c)
                if f - 1 >= 0 and f + 1 < 600:
                    c = 0.5 * (x_best[f - 1] + x_best[f + 1])
                    c[6:9] = 0.0
                    cands.append(c)
                cands_arr = np.array(cands, dtype=np.float64)
                pc = evaluator.eval_subset(np.full(len(cands_arr), f, dtype=np.int64), cands_arr, batch_size=16)
                mc = np.mean((pc - gt_pose[f]) ** 2, axis=1)
                clean_inits.append(cands_arr[int(np.argmin(mc))])

            stub_quad = np.repeat(stub, 4)
            cand_x = np.empty((4 * len(stub), 9), dtype=np.float64)
            for i, f in enumerate(stub):
                cand_x[4 * i + 0] = x_best[f].copy()
                cand_x[4 * i + 1] = clean_inits[i].copy()
                cand_x[4 * i + 2] = x_best[f] + rng.normal(0.0, 0.015, 9)
                cand_x[4 * i + 3] = med_x + rng.normal(0.0, 0.02, 9)
            cand_p = evaluator.eval_subset(stub_quad, cand_x, batch_size=16)
            cand_mse = np.mean((cand_p - gt_pose[stub_quad]) ** 2, axis=1)

            for rit in range(1, 9):
                p_cur, J_ag = compute_ag_jac(posenet, sem_mm, gt_seg, stub_quad, cand_x, u_grid, v_grid, rho_grid, batch_size=8)
                cand_J = J_ag
                cand_p = p_cur
                cand_mse = np.mean((p_cur - gt_pose[stub_quad]) ** 2, axis=1)
                for lam, alpha in proposals:
                    r = (cand_p - gt_pose[stub_quad]).astype(np.float64)
                    dx = np.zeros_like(cand_x)
                    for i in range(len(stub_quad)):
                        Jt = cand_J[i].astype(np.float64)
                        d = -np.linalg.solve(Jt.T @ Jt + lam * np.eye(9), Jt.T @ r[i])
                        m = float(np.abs(d).max())
                        if m > 0.05:
                            d *= 0.05 / m
                        dx[i] = d
                    x_try = cand_x + alpha * dx
                    p_try = evaluator.eval_subset(stub_quad, x_try, batch_size=16)
                    m_try = np.mean((p_try - gt_pose[stub_quad]) ** 2, axis=1)
                    better = m_try < cand_mse
                    if better.any():
                        cand_x[better] = x_try[better]
                        cand_p[better] = p_try[better]
                        cand_mse[better] = m_try[better]
                max_min = max(float(np.min(cand_mse[4 * i:4 * i + 4])) for i in range(len(stub)))
                print(f"  Restart AGLM it {rit}/8 ({time.time()-t0:.1f}s): max_quad_min={max_min:.3e}", flush=True)

            for i, f in enumerate(stub):
                sub_m = cand_mse[4 * i:4 * i + 4]
                w_cand = 4 * i + int(np.argmin(sub_m))
                if cand_mse[w_cand] < mse_best[f]:
                    x_best[f] = cand_x[w_cand]
                    p_best[f] = cand_p[w_cand]
                    mse_best[f] = float(cand_mse[w_cand])
                    dirty_jac[f] = True

        sync_idx = np.where(dirty_jac)[0]
        if len(sync_idx) > 0:
            print(f"Syncing final autograd Jacobians on {len(sync_idx)} moved frames...", flush=True)
            p_s, J_s = compute_ag_jac(posenet, sem_mm, gt_seg, sync_idx, x_best[sync_idx], u_grid, v_grid, rho_grid, batch_size=8)
            p_best[sync_idx] = p_s
            J[sync_idx] = J_s
            mse_best[sync_idx] = np.mean((p_s - gt_pose[sync_idx]) ** 2, axis=1)

        np.save(WORK / "knobs_opt_600.npy", x_best.astype(np.float32))
        np.save(WORK / "pose_p_opt_600.npy", p_best.astype(np.float32))
        np.save(WORK / "pose_J_opt_600.npy", J.astype(np.float32))
        print(
            f"\nFINAL AGLM 600f Continuous PoseNet MSE: {mse_best.mean():.8e} "
            f"(sqrt(10*mse)={np.sqrt(10*mse_best.mean()):.6f}), median={np.median(mse_best):.8e}, "
            f"max={mse_best.max():.8e}, >2e-7={(mse_best>2e-7).sum()}",
            flush=True,
        )


if __name__ == "__main__":
    main()
