"""Pareto front, 2D hypervolume and hypervolume improvement (both objectives minimized).

The optimization uses the pair (F, -Rate). hvi_2d_vectorized mirrors the paper code.
"""
import numpy as np


def pareto_mask(Y):
    """Non-dominated rows of Y (N, 2), both minimized. Ties keep the first copy."""
    Y = np.asarray(Y, float)
    order = np.lexsort((Y[:, 1], Y[:, 0]))
    mask = np.zeros(len(Y), bool)
    best = np.inf
    for i in order:
        if Y[i, 1] < best:
            mask[i] = True
            best = Y[i, 1]
    return mask


def hv_2d(Y, ref):
    """Exact hypervolume of Y (N, 2) w.r.t. ref, both minimized."""
    Y = np.asarray(Y, float)
    if len(Y) == 0:
        return 0.0
    Y = Y[(Y[:, 0] < ref[0]) & (Y[:, 1] < ref[1])]
    if len(Y) == 0:
        return 0.0
    P = Y[pareto_mask(Y)]
    P = P[np.argsort(P[:, 0])]
    right = np.append(P[1:, 0], ref[0])
    return float(np.sum((right - P[:, 0]) * (ref[1] - P[:, 1])))


def hvi_2d_vectorized(pf_sorted, ref_point, new_points):
    """HV improvement of each new point over a front sorted by the first objective."""
    C = len(new_points)
    K = len(pf_sorted)
    f_new, r_new = new_points[:, 0], new_points[:, 1]
    hvi = np.zeros(C)
    if K == 0:
        return np.maximum(ref_point[0] - f_new, 0.0) * np.maximum(ref_point[1] - r_new, 0.0)
    pf_f, pf_r = pf_sorted[:, 0], pf_sorted[:, 1]
    insert_idx = np.searchsorted(pf_f, f_new, side='right')
    ceiling = np.where(insert_idx == 0, ref_point[1], pf_r[insert_idx - 1])
    dominated = (r_new >= ceiling) | (f_new >= ref_point[0]) | (r_new >= ref_point[1])
    for ci in np.where(~dominated)[0]:
        fn, rn = f_new[ci], r_new[ci]
        idx = insert_idx[ci]
        right = pf_f[idx] if idx < K else ref_point[0]
        gain = (right - fn) * (ceiling[ci] - rn)
        j = idx
        while j < K and pf_r[j] > rn:
            next_f = pf_f[j + 1] if j + 1 < K else ref_point[0]
            gain += (next_f - pf_f[j]) * (pf_r[j] - rn)
            j += 1
        hvi[ci] = gain
    return hvi


def front_in(Y, ref):
    """Sorted non-dominated front of Y inside the reference box."""
    Y = np.asarray(Y, float).reshape(-1, 2)
    Y = Y[(Y[:, 0] < ref[0]) & (Y[:, 1] < ref[1])]
    P = Y[pareto_mask(Y)] if len(Y) else Y
    return P[np.argsort(P[:, 0])]


def greedy_pick(pool_Y, pool_cand, base_Y, ref, k):
    """Greedy HV-gain batch. pool_Y (P, 2) minimized; pool_cand (P,) candidate ids.
    A candidate is picked at most once. Returns (candidate ids, gains)."""
    front = front_in(base_Y, ref)
    picked, gains = [], []
    for _ in range(k):
        hvi = hvi_2d_vectorized(front, ref, pool_Y)
        if picked:
            hvi[np.isin(pool_cand, picked)] = -1.0
        b = int(np.argmax(hvi))
        if hvi[b] <= 0:
            break
        picked.append(int(pool_cand[b]))
        gains.append(float(hvi[b]))
        front = front_in(np.vstack([front, pool_Y[b]]), ref)
    return picked, gains


def normalized_hv(F, Rate, ranges):
    """Benchmark metric: F and -Rate min-max normalized with the reference-set ranges, reference point (1, 1)."""
    Fn = (np.asarray(F) - ranges['F_min']) / (ranges['F_max'] - ranges['F_min'])
    Rn = (ranges['Rate_max'] - np.asarray(Rate)) / (ranges['Rate_max'] - ranges['Rate_min'])
    return hv_2d(np.column_stack([Fn, Rn]), (1.0, 1.0))
