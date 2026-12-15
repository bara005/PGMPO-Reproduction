"""
Objective and loss variants used for the reproduction experiments (added by the BI project team).

pgmpo_loss(..., pref_model='bt', pairs='best', objective='makespan') reproduces the loss of the
authors' original train_model.py exactly; the other options implement the paper's variants:
    pref_model='exp'   -> Fig. 4c, unbounded exponential preference model sigma(u) = exp(u)
    pairs='all'        -> Fig. 5 "w/o BR", all C(C-1)/2 preference pairs instead of best-reference pairs
    objective='tardiness' -> Fig. 4a, solutions ranked by total tardiness instead of makespan
"""
import numpy as np
import torch

EPS = 1e-8


def total_tardiness(env):
    """
    Total tardiness sum_j max(C_j - D_j, 0) of the finished schedules in `env` (one value per env).
    Deadlines follow the paper / Smit et al. (2026): D_j = sum over the job's operations of the
    shortest processing time among the operation's eligible machines.
    Works for both FJSPEnvForSameOpNums and FJSPEnvForVariousOpNums (padded operations are ignored).
    """
    pt = env.true_op_pt                                      # [E, N, M], 0 = machine not eligible
    min_pt = np.where(pt > 0, pt, np.inf).min(axis=-1)       # [E, N]
    min_pt[np.isinf(min_pt)] = 0                             # padded (dummy) operations
    csum = np.cumsum(min_pt, axis=1)                         # [E, N]
    first = env.job_first_op_id.astype(int)                  # [E, J]
    last = env.job_last_op_id.astype(int)                    # [E, J]
    deadline = (np.take_along_axis(csum, last, axis=1)
                - np.take_along_axis(csum, first, axis=1)
                + np.take_along_axis(min_pt, first, axis=1))
    completion = np.take_along_axis(env.true_op_ct, last, axis=1)
    return np.maximum(completion - deadline, 0).sum(axis=1)


def _log_pref(x, pref_model):
    if pref_model == 'bt':
        return torch.log(torch.sigmoid(x) + EPS)   # Bradley-Terry (paper)
    if pref_model == 'exp':
        return x                                   # log(exp(x)) = x, unbounded
    raise ValueError(pref_model)


def pgmpo_loss(obj, log_prob, pref_model='bt', pairs='best', objective='makespan'):
    """
    :param obj: [P, C] objective values to MINIMISE (makespan or total tardiness), one row per instance
    :param log_prob: [P, C] length-normalised trajectory log-likelihoods (sum log pi / number of steps)
    :return: scalar loss
    """
    P, C = obj.shape
    if objective == 'makespan':
        # identical to the original code: f = -Cmax, beta-ratio = (f_l + eps) / f_best
        f = -obj
        def ratio(f_win, f_lose):
            return (f_lose + EPS) / f_win
    else:
        # tardiness can be 0 for the best solution, so the paper's ratio f_l / f_best is undefined;
        # we shift by 1: beta-ratio = (T_l + 1) / (T_best + 1)   (documented deviation)
        f = -obj
        def ratio(f_win, f_lose):
            return (-f_lose + 1.0) / (-f_win + 1.0)

    if pairs == 'best':
        best_idx = f.argmax(dim=1, keepdim=True)
        f_best = f.gather(1, best_idx)
        lp_best = log_prob.gather(1, best_idx)
        preference = (f_best > f).float()
        x = ratio(f_best, f) * (lp_best - log_prob)
        logp = _log_pref(x, pref_model)
        mask = torch.ones_like(preference, dtype=torch.bool)
        mask.scatter_(1, best_idx, False)               # drop the self-comparison
        return -torch.mean(logp[mask] * preference[mask])

    if pairs == 'all':
        # winner i (rows) vs loser j (columns); ties contribute 0, as in the original code
        f_i, f_j = f.unsqueeze(2), f.unsqueeze(1)          # [P, C, 1], [P, 1, C]
        preference = (f_i > f_j).float()
        x = ratio(f_i, f_j) * (log_prob.unsqueeze(2) - log_prob.unsqueeze(1))
        logp = _log_pref(x, pref_model)
        n_pairs = P * C * (C - 1) / 2
        return -(logp * preference).sum() / n_pairs

    raise ValueError(pairs)
