#!/usr/bin/env python3
import argparse
import copy
import os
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
from phase2_fit_carrier import FastPoseEval
from phase2_fix_outliers import compute_ag_jac, slave_diff

PROPS_S2 = [
    (1e-2, 1.0), (1e-1, 1.0), (1e-3, 1.0), (1.0, 1.0),
    (1e-2, 0.3), (1e-3, 0.25), (1e-1, 0.1), (1e-4, 1.0),
]
PROPS_B2 = [
    (1e-2, 1.0), (1e-3, 1.0), (1e-2, 0.3),
]


def atomic_save_npy(path: Path, arr: np.ndarray):
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


class CachedChunkPoseEval:
    def __init__(self, posenet_cl, sem_mm, tok_rdo: np.ndarray, start: int, end: int):
        self.s = start
        self.e = end
        self.posenet_cl = posenet_cl
        self.sem = torch.from_numpy(np.asarray(sem_mm[start:end], dtype=np.float32)).clamp(0.0, 255.0)
        tok_t = torch.from_numpy(tok_rdo[start:end]).long()
        self.hood, self.top = dz_motion.hood_of(tok_t)
        self.mr = dz_motion.road_mask(tok_t)
        self.softA = dz_motion.soften(self.sem, 1)
        self.u_g, self.v_g = dz_motion.pixel_grid(torch.device("cpu"))
        self.rho_g = ((self.v_g - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)

    @torch.inference_mode()
    def eval_local(self, loc_idx: np.ndarray, knobs_sub: np.ndarray, batch_size: int = 8) -> np.ndarray:
        N = len(loc_idx)
        out = np.empty((N, 6), dtype=np.float32)
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            idx_t = torch.from_numpy(loc_idx[s:e]).long()
            B = e - s
            sem_b = self.sem[idx_t]
            kn_b = torch.from_numpy(knobs_sub[s:e].astype(np.float32))
            sl_b = slave_diff(sem_b, self.softA[idx_t], self.hood[idx_t], self.top[idx_t], self.mr[idx_t], kn_b, self.u_g, self.v_g, self.rho_g)
            pair = torch.stack([sl_b, sem_b], dim=1)
            yuv = einops.rearrange(rgb_to_yuv6(pair.reshape(-1, 3, 384, 512)), "(b t) c h w -> b (t c) h w", b=B, t=2, c=6)
            yuv = yuv.to(memory_format=torch.channels_last)
            out[s:e] = self.posenet_cl(yuv)["pose"][..., :6].numpy()
        return out


def run_stage_a(posenet_cl, ev_exact, sem_mm, tok_rdo, gt_pose):
    t0 = time.time()
    x = np.load(WORK / "knobs_opt_600.npy").astype(np.float64)
    J_old = np.load(WORK / "pose_J_opt_600.npy").astype(np.float64)
    p = np.empty((600, 6), dtype=np.float32)
    mse = np.empty(600, dtype=np.float64)

    for cs, ce in ((0, 300), (300, 600)):
        N_c = ce - cs
        cev = CachedChunkPoseEval(posenet_cl, sem_mm, tok_rdo, cs, ce)
        loc_all = np.arange(N_c, dtype=np.int64)
        gt_c = gt_pose[cs:ce]
        x_c = x[cs:ce]
        J_c = J_old[cs:ce]

        p_c = cev.eval_local(loc_all, x_c, batch_size=8)
        m_c = np.mean((p_c - gt_c) ** 2, axis=1)
        print(f"Stage A chunk [{cs}:{ce}] init ({time.time()-t0:.1f}s): MSE={m_c.mean():.4e}, med={np.median(m_c):.3e}, >1e-7={int((m_c>1e-7).sum())}", flush=True)

        for it in range(1, 7):
            w_tail = 1e-4 if it <= 3 else 1e-6
            reg = np.diag([0.0] * 6 + [w_tail] * 3)
            if it <= 2:
                tail_n = np.linalg.norm(x_c[:, 6:9], axis=1)
                rem = np.where((m_c > 5e-9) | (tail_n > 1e-3))[0]
            else:
                rem = np.where(m_c > 1e-8)[0]
            if len(rem) == 0:
                break

            r = (p_c[rem] - gt_c[rem]).astype(np.float64)
            dx = np.zeros((len(rem), 9), dtype=np.float64)
            for k, li in enumerate(rem):
                Jt = J_c[li]
                H = Jt.T @ Jt + 1e-4 * np.eye(9) + reg
                tail = np.array([0.0] * 6 + x_c[li, 6:9].tolist(), dtype=np.float64)
                rhs = Jt.T @ r[k] + w_tail * tail
                d = -np.linalg.solve(H, rhs)
                md = float(np.abs(d).max())
                if md > 0.04:
                    d *= 0.04 / md
                dx[k] = d

            for alpha in (1.0, 0.3):
                sl = np.where(m_c[rem] > 1e-8)[0] if alpha == 0.3 else np.arange(len(rem))
                if len(sl) == 0:
                    break
                sub = rem[sl]
                xt = x_c[sub] + alpha * dx[sl]
                pt = cev.eval_local(sub, xt, batch_size=8)
                mt = np.mean((pt - gt_c[sub]) ** 2, axis=1)
                b = mt < m_c[sub]
                if b.any():
                    w = sub[b]
                    x_c[w] = xt[b]
                    p_c[w] = pt[b]
                    m_c[w] = mt[b]

            print(
                f"  [Stage A [{cs}:{ce}] it {it}/6] ({time.time()-t0:.1f}s, act={len(rem):3d}): "
                f"MSE={m_c.mean():.4e}, med={np.median(m_c):.3e}, max={m_c.max():.3e}, >1e-7={int((m_c>1e-7).sum())}",
                flush=True,
            )
        x[cs:ce] = x_c
        p[cs:ce] = p_c
        mse[cs:ce] = m_c

    # Sync exact NCHW PoseNet predictions once across 600f
    p = ev_exact.eval_subset(np.arange(600, dtype=np.int64), x, batch_size=16)
    mse = np.mean((p - gt_pose) ** 2, axis=1)
    atomic_save_npy(WORK / "knobs_rdo_9k_600.npy", x.astype(np.float32))
    atomic_save_npy(WORK / "pose_p_rdo_9k_600.npy", p.astype(np.float32))
    print(
        f"\nSTAGE A DONE in {time.time()-t0:.1f}s: 600f MSE={mse.mean():.8e} (sqrt={np.sqrt(10*mse.mean()):.6f}), "
        f"median={np.median(mse):.4e}, max={mse.max():.4e}, >1e-7={int((mse>1e-7).sum())}, >2e-7={int((mse>2e-7).sum())}",
        flush=True,
    )


def run_stage_a2(posenet_cl, sem_mm, tok_rdo, gt_pose):
    t0 = time.time()
    x = np.load(WORK / "knobs_rdo_9k_600.npy").astype(np.float64)
    p = np.load(WORK / "pose_p_rdo_9k_600.npy").astype(np.float64)
    J_old = np.load(WORK / "pose_J_opt_600.npy").astype(np.float64)
    mse = np.mean((p - gt_pose) ** 2, axis=1)
    print(f"Stage A2 Start: 600f MSE={mse.mean():.8e}, med={np.median(mse):.3e}, >1e-7={int((mse>1e-7).sum())}, >2e-8={int((mse>2e-8).sum())}", flush=True)

    for cs, ce in ((0, 300), (300, 600)):
        gt_c = gt_pose[cs:ce]
        x_c = x[cs:ce]
        p_c = p[cs:ce]
        m_c = mse[cs:ce]
        J_c = J_old[cs:ce]
        if int((m_c > 2e-8).sum()) == 0:
            continue
        cev = CachedChunkPoseEval(posenet_cl, sem_mm, tok_rdo, cs, ce)

        for it in range(1, 6):
            rem = np.where(m_c > 2e-8)[0]
            if len(rem) == 0:
                break
            r = (p_c[rem] - gt_c[rem]).astype(np.float64)
            dx = np.zeros((len(rem), 9), dtype=np.float64)
            for k, li in enumerate(rem):
                Jt = J_c[li]
                d = -np.linalg.solve(Jt.T @ Jt + 1e-4 * np.eye(9), Jt.T @ r[k])
                md = float(np.abs(d).max())
                if md > 0.04:
                    d *= 0.04 / md
                dx[k] = d

            for alpha in (1.0, 0.3):
                sl = np.where(m_c[rem] > 2e-8)[0] if alpha == 0.3 else np.arange(len(rem))
                if len(sl) == 0:
                    break
                sub = rem[sl]
                xt = x_c[sub] + alpha * dx[sl]
                pt = cev.eval_local(sub, xt, batch_size=8)
                mt = np.mean((pt - gt_c[sub]) ** 2, axis=1)
                b = mt < m_c[sub]
                if b.any():
                    w = sub[b]
                    x_c[w] = xt[b]
                    p_c[w] = pt[b]
                    m_c[w] = mt[b]

            print(
                f"  [Stage A2 [{cs}:{ce}] it {it}/5] ({time.time()-t0:.1f}s, act={len(rem):3d}): "
                f"MSE={m_c.mean():.4e}, med={np.median(m_c):.3e}, max={m_c.max():.3e}, >1e-7={int((m_c>1e-7).sum())}",
                flush=True,
            )
        x[cs:ce] = x_c
        p[cs:ce] = p_c
        mse[cs:ce] = m_c

    atomic_save_npy(WORK / "knobs_rdo_9k_600.npy", x.astype(np.float32))
    atomic_save_npy(WORK / "pose_p_rdo_9k_600.npy", p.astype(np.float32))
    print(
        f"\nSTAGE A2 DONE in {time.time()-t0:.1f}s: 600f MSE={mse.mean():.8e} (sqrt={np.sqrt(10*mse.mean()):.6f}), "
        f"median={np.median(mse):.4e}, max={mse.max():.4e}, >1e-7={int((mse>1e-7).sum())}, >1e-6={int((mse>1e-6).sum())}",
        flush=True,
    )


def run_stage_b1(posenet, ev_exact, sem_mm, tok_rdo, gt_pose, u_grid, v_grid, rho_grid, start: int, end: int):
    t0 = time.time()
    x = np.load(WORK / "knobs_rdo_9k_600.npy").astype(np.float64)
    p = np.load(WORK / "pose_p_rdo_9k_600.npy").astype(np.float64)
    mse = np.mean((p - gt_pose) ** 2, axis=1)
    rem = np.array([f for f in range(start, end) if mse[f] > 1e-7], dtype=np.int64)
    print(f"Stage B1 [{start}:{end}] Start ({len(rem)} frames > 1e-7): chunk MSE={mse[start:end].mean():.8e}, max={mse[start:end].max():.4e}", flush=True)

    reg9 = np.diag([0.0] * 6 + [1e-11] * 3)
    for it in range(1, 8):
        if len(rem) == 0:
            break
        p_cur, J_ag = compute_ag_jac(posenet, sem_mm, tok_rdo, rem, x[rem], u_grid, v_grid, rho_grid, batch_size=8)
        p[rem] = p_cur
        mse[rem] = np.mean((p_cur - gt_pose[rem]) ** 2, axis=1)
        p_ref = p_cur.copy()

        for lam, alpha in PROPS_S2:
            sl = np.where(mse[rem] > 1e-8)[0]
            if len(sl) == 0:
                break
            sub = rem[sl]
            r = (p_ref[sl] - gt_pose[sub]).astype(np.float64)
            dx = np.zeros((len(sub), 9), dtype=np.float64)
            for k, loc_i in enumerate(sl):
                Jt = J_ag[loc_i].astype(np.float64)
                tail = np.array([0.0] * 6 + x[sub[k], 6:9].tolist(), dtype=np.float64)
                rhs = Jt.T @ r[k] + 1e-11 * tail
                d = -np.linalg.solve(Jt.T @ Jt + lam * np.eye(9) + reg9, rhs)
                md = float(np.abs(d).max())
                if md > 0.05:
                    d *= 0.05 / md
                dx[k] = d
            xt = x[sub] + alpha * dx
            pt = ev_exact.eval_subset(sub, xt, batch_size=16)
            mt = np.mean((pt - gt_pose[sub]) ** 2, axis=1)
            b = mt < mse[sub]
            if b.any():
                w = sub[b]
                x[w] = xt[b]
                p[w] = pt[b]
                mse[w] = mt[b]
                p_ref[sl[b]] = pt[b]

        rem = np.array([f for f in range(start, end) if mse[f] > 1e-7], dtype=np.int64)
        print(
            f"  [Stage B1 [{start}:{end}] it {it}/7] ({time.time()-t0:.1f}s): chunk MSE={mse[start:end].mean():.8e}, max={mse[start:end].max():.4e}, >1e-7={len(rem)}",
            flush=True,
        )

    # Multi-start recovery on up to 12 worst frames STILL > 1e-7 inside [start:end]
    stub = np.array([f for f in range(start, end) if mse[f] > 1e-7], dtype=np.int64)
    if len(stub) > 0:
        if len(stub) > 12:
            stub = stub[np.argsort(mse[stub])[::-1][:12]]
        print(f"Stage B1 [{start}:{end}] Multi-start recovery on {len(stub)} worst frames: {stub.tolist()}", flush=True)
        for gf in stub:
            gf = int(gf)
            base_c = np.zeros(9, dtype=np.float64)
            base_c[0] = -1.18
            starts = [
                x[gf - 1].copy() if gf > 0 else base_c.copy(),
                x[gf + 1].copy() if gf + 1 < 600 else base_c.copy(),
                base_c.copy(),
            ]
            rng = np.random.default_rng(1234 + gf)
            for _ in range(3):
                starts.append(base_c + rng.normal(0.0, 0.05, 9))
            starts_arr = np.array(starts, dtype=np.float64)
            f_rep = np.full(6, gf, dtype=np.int64)
            p_st = ev_exact.eval_subset(f_rep, starts_arr, batch_size=6)
            m_st = np.mean((p_st - gt_pose[gf]) ** 2, axis=1)

            for rit in range(1, 11):
                if m_st.min() < 5e-8:
                    break
                p_cur, J_st = compute_ag_jac(posenet, sem_mm, tok_rdo, f_rep, starts_arr, u_grid, v_grid, rho_grid, batch_size=6)
                m_st = np.mean((p_cur - gt_pose[gf]) ** 2, axis=1)
                p_ref = p_cur.copy()
                for lam, alpha in PROPS_S2:
                    if m_st.min() < 5e-8:
                        break
                    r = (p_ref - gt_pose[gf]).astype(np.float64)
                    dx = np.zeros_like(starts_arr)
                    for i in range(6):
                        Jt = J_st[i].astype(np.float64)
                        d = -np.linalg.solve(Jt.T @ Jt + lam * np.eye(9), Jt.T @ r[i])
                        md = float(np.abs(d).max())
                        if md > 0.05:
                            d *= 0.05 / md
                        dx[i] = d
                    xt = starts_arr + alpha * dx
                    pt = ev_exact.eval_subset(f_rep, xt, batch_size=6)
                    mt = np.mean((pt - gt_pose[gf]) ** 2, axis=1)
                    b = mt < m_st
                    if b.any():
                        starts_arr[b] = xt[b]
                        p_st[b] = pt[b]
                        m_st[b] = mt[b]
                        p_ref[b] = pt[b]
            bi = int(np.argmin(m_st))
            print(f"  f={gf:3d} recovery: {mse[gf]:.3e} -> {m_st[bi]:.3e}", flush=True)
            if m_st[bi] < mse[gf]:
                x[gf] = starts_arr[bi]
                p[gf] = p_st[bi]
                mse[gf] = float(m_st[bi])

    atomic_save_npy(WORK / "knobs_rdo_9k_600.npy", x.astype(np.float32))
    atomic_save_npy(WORK / "pose_p_rdo_9k_600.npy", p.astype(np.float32))
    print(
        f"\nSTAGE B1 [{start}:{end}] DONE in {time.time()-t0:.1f}s: chunk >1e-7={int((mse[start:end]>1e-7).sum())}, chunk max={mse[start:end].max():.4e} | "
        f"FULL 600f MSE={mse.mean():.8e}, max={mse.max():.4e}, >1e-7={int((mse>1e-7).sum())}",
        flush=True,
    )


def run_stage_b2(posenet_cl, sem_mm, tok_rdo, gt_pose):
    t0 = time.time()
    x9 = np.load(WORK / "knobs_rdo_9k_600.npy").astype(np.float64)
    p9 = np.load(WORK / "pose_p_rdo_9k_600.npy").astype(np.float64)
    J_old = np.load(WORK / "pose_J_opt_600.npy").astype(np.float64)
    mse9 = np.mean((p9 - gt_pose) ** 2, axis=1)

    cand_mask = np.max(np.abs(x9[:, 6:9]), axis=1) <= 0.04
    cand_all = np.where(cand_mask)[0]
    print(f"Stage B2 Smart 6k Candidates (max|x[6:9]|<=0.04): {len(cand_all)}/600 frames", flush=True)

    x6 = x9.copy()
    for t in cand_all:
        J6 = J_old[t, :, :6]
        rhs = J_old[t, :, 6:9] @ x9[t, 6:9] - (p9[t] - gt_pose[t])
        dx6 = np.linalg.solve(J6.T @ J6 + 5e-3 * np.eye(6), J6.T @ rhs)
        x6[t, :6] += np.clip(dx6, -0.15, 0.15)
        x6[t, 6:9] = 0.0

    p6 = p9.copy()
    mse6 = mse9.copy()

    for cs, ce in ((0, 300), (300, 600)):
        c_loc = np.where(cand_mask[cs:ce])[0]
        if len(c_loc) == 0:
            continue
        cev = CachedChunkPoseEval(posenet_cl, sem_mm, tok_rdo, cs, ce)
        gt_c = gt_pose[cs:ce]
        x6_c = x6[cs:ce]
        p6_c = p6[cs:ce]
        m6_c = mse6[cs:ce]
        J_c = J_old[cs:ce]

        p6_c[c_loc] = cev.eval_local(c_loc, x6_c[c_loc], batch_size=8)
        m6_c[c_loc] = np.mean((p6_c[c_loc] - gt_c[c_loc]) ** 2, axis=1)
        print(f"  Chunk [{cs}:{ce}] init ({len(c_loc)} cands, {time.time()-t0:.1f}s): cand_med={np.median(m6_c[c_loc]):.3e}, <=8e-8={int((m6_c[c_loc]<=8e-8).sum())}/{len(c_loc)}", flush=True)

        for it in range(1, 5):
            rem = c_loc[m6_c[c_loc] > 4e-8]
            if len(rem) == 0:
                break
            r = (p6_c[rem] - gt_c[rem]).astype(np.float64)
            dx = np.zeros((len(rem), 9), dtype=np.float64)
            for k, li in enumerate(rem):
                J6 = J_c[li, :, :6]
                d6 = -np.linalg.solve(J6.T @ J6 + 1e-3 * np.eye(6), J6.T @ r[k])
                md = float(np.abs(d6).max())
                if md > 0.04:
                    d6 *= 0.04 / md
                dx[k, :6] = d6
            for alpha in (1.0, 0.3):
                sl = np.where(m6_c[rem] > 4e-8)[0] if alpha == 0.3 else np.arange(len(rem))
                if len(sl) == 0:
                    break
                sub = rem[sl]
                xt = x6_c[sub] + alpha * dx[sl]
                pt = cev.eval_local(sub, xt, batch_size=8)
                mt = np.mean((pt - gt_c[sub]) ** 2, axis=1)
                b = mt < m6_c[sub]
                if b.any():
                    w = sub[b]
                    x6_c[w] = xt[b]
                    p6_c[w] = pt[b]
                    m6_c[w] = mt[b]
        x6[cs:ce] = x6_c
        p6[cs:ce] = p6_c
        mse6[cs:ce] = m6_c
        print(f"  Chunk [{cs}:{ce}] after 4 Frozen-J6 iters ({time.time()-t0:.1f}s): cand <=8e-8={int((m6_c[c_loc]<=8e-8).sum())}/{len(c_loc)}", flush=True)

    use_6 = cand_mask & ((mse6 <= 8e-8) | (mse6 <= mse9 * 1.25 + 4e-8))
    x_sparse = np.where(use_6[:, None], x6, x9)
    p_sparse = np.where(use_6[:, None], p6, p9)
    mse_sp = np.mean((p_sparse - gt_pose) ** 2, axis=1)
    nz678 = int((x_sparse[:, 6:9] != 0.0).sum())

    atomic_save_npy(WORK / "knobs_rdo_sparse_600.npy", x_sparse.astype(np.float32))
    print(
        f"\nSTAGE B2 DONE in {time.time()-t0:.1f}s: selected 6-knob on n_6k={int(use_6.sum())}/600! "
        f"600f MSE={mse_sp.mean():.8e} (sqrt={np.sqrt(10*mse_sp.mean()):.6f}), "
        f"median={np.median(mse_sp):.4e}, max={mse_sp.max():.4e}, >1e-7={int((mse_sp>1e-7).sum())}, nz678={nz678}/1800",
        flush=True,
    )


def run_stage_c(posenet, sem_mm, tok_rdo, gt_pose, u_grid, v_grid, rho_grid, start: int, end: int):
    t0 = time.time()
    x = np.load(WORK / "knobs_rdo_sparse_600.npy").astype(np.float32)
    p_pr = WORK / "pose_p_rdo_600.npy"
    p_jr = WORK / "pose_J_rdo_600.npy"
    p_all = np.load(p_pr) if p_pr.exists() else np.zeros((600, 6), dtype=np.float32)
    J_all = np.load(p_jr) if p_jr.exists() else np.zeros((600, 6, 9), dtype=np.float32)

    for s in range(start, end, 100):
        e = min(s + 100, end)
        idx = np.arange(s, e, dtype=np.int64)
        ps, Js = compute_ag_jac(posenet, sem_mm, tok_rdo, idx, x[idx], u_grid, v_grid, rho_grid, batch_size=8)
        p_all[idx] = ps
        J_all[idx] = Js
        print(f"  [Stage C autograd J] [{start}:{e}] ({time.time()-t0:.1f}s)", flush=True)

    atomic_save_npy(p_pr, p_all)
    atomic_save_npy(p_jr, J_all)

    if end == 600:
        mse = np.mean((p_all - gt_pose) ** 2, axis=1)
        col_norms = np.sqrt(np.mean(np.sum(J_all.astype(np.float64) ** 2, axis=1), axis=0))
        nz678 = int((x[:, 6:9] != 0.0).sum())
        print(
            f"\nFINAL STAGE C 600f Continuous PoseNet MSE: {mse.mean():.8e} (sqrt(10*mse)={np.sqrt(10*mse.mean()):.6f}), "
            f"median={np.median(mse):.4e}, max={mse.max():.4e}, >1e-7={int((mse>1e-7).sum())}, nz678={nz678}/1800",
            flush=True,
        )
        print("Mean Jacobian col norms:", [f"{v:.3f}" for v in col_norms], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["a", "a2", "b1", "b2", "c"], required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=600)
    args = ap.parse_args()

    torch.set_num_threads(2)
    tok_rdo = np.load(WORK / "tok_rdo_600.npy")
    gt_pose = np.load(WORK / "gt_pose.npy")
    sem_mm = np.memmap(WORK / "sem_rdo_600.f16", mode="r", dtype=np.float16, shape=(600, 3, 384, 512))

    net = DistortionNet().eval()
    net.load_state_dicts(posenet_sd_path, segnet_sd_path, torch.device("cpu"))
    posenet = net.posenet.eval()
    for p in posenet.parameters():
        p.requires_grad_(False)
    posenet_cl = copy.deepcopy(posenet).to(memory_format=torch.channels_last).eval()
    ev_exact = FastPoseEval(net, sem_mm, tok_rdo)
    u_grid, v_grid = dz_motion.pixel_grid(torch.device("cpu"))
    rho_grid = ((v_grid - dz_motion.V0) / dz_motion.FX).clamp_min(0.0)

    if args.stage == "a":
        run_stage_a(posenet_cl, ev_exact, sem_mm, tok_rdo, gt_pose)
    elif args.stage == "a2":
        run_stage_a2(posenet_cl, sem_mm, tok_rdo, gt_pose)
    elif args.stage == "b1":
        run_stage_b1(posenet, ev_exact, sem_mm, tok_rdo, gt_pose, u_grid, v_grid, rho_grid, args.start, args.end)
    elif args.stage == "b2":
        run_stage_b2(posenet_cl, sem_mm, tok_rdo, gt_pose)
    elif args.stage == "c":
        run_stage_c(posenet, sem_mm, tok_rdo, gt_pose, u_grid, v_grid, rho_grid, args.start, args.end)


if __name__ == "__main__":
    main()
