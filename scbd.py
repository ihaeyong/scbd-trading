"""SCBD, equations (1) and (2). Use G=6 for crisis data. sup=True selects the conservative denominator."""

import math, numpy as np
LG = {}
def _lg(K, n):                                   # tables of lgamma(i + 1/2) and lgamma(i + K/2)
    if K not in LG or len(LG[K][0]) <= n: LG[K] = (np.array([math.lgamma(i + .5) for i in range(n + 2)]), np.array([math.lgamma(i + K / 2) for i in range(n + 2)]))
    return LG[K]
def kt(c):                                       # log Krichevsky-Trofimov (Dirichlet 1/2) marginal of counts c[..., K]
    K = c.shape[-1]; n = c.sum(-1); A, B = _lg(K, int(n.max())); return math.lgamma(K / 2) - K * math.lgamma(.5) + A[c].sum(-1) - B[n]
def xlogx(c): return np.where(c > 0, c * np.log(np.maximum(c, 1)), 0.)
def ml(c): return xlogx(c).sum(-1) - xlogx(c.sum(-1))   # log sup_p p^c
def counts(g, a, G, K):                          # cumulative counts [rep, T+1, G, K]
    o = np.zeros(g.shape + (G, K), np.int32); i, j = np.indices(g.shape); o[i, j, g, a] = 1
    return np.concatenate([np.zeros_like(o[:, :1]), np.cumsum(o, 1, dtype=np.int32)], 1)
def log_bf(gc, ac, gs, as_, G=3, K=4, every=25, sup=False):
    """RCD statistic. For restart s and class g, the Bayes factor of 'a new action law since s' against 'one common law':
         B_gs(t) = KT(cal_g + stream_g[<s]) KT(stream_g[s..t]) / KT(cal_g + stream_g[..t]);   sup=True puts sup_p p^counts below instead (valid for every p, but conservative).
       R(t) = sum_s w_s prod_g (1/2 + 1/2 B_gs(t)):  the half weight lets only some classes change. Returns log R(t) [rep, T]."""
    T = gs.shape[1]; cal = counts(gc, ac, G, K)[:, -1]; S = counts(gs, as_, G, K); tot = cal[:, None] + S[:, 1:]; den = ml(tot) if sup else kt(tot)
    st = np.arange(0, T, every); w = 1 / ((np.arange(len(st)) + 1.) * (np.arange(len(st)) + 2.)); out = np.full(gs.shape, -np.inf)
    for s, ws in zip(st, w):
        b = kt(cal + S[:, s])[:, None] + kt(S[:, s + 1:] - S[:, s][:, None]) - den[:, s:]
        out[:, s:] = np.logaddexp(out[:, s:], np.logaddexp(b, 0).sum(-1) - G * math.log(2) + math.log(ws))
        out[:, :s] = np.logaddexp(out[:, :s], math.log(ws))      # a restart not reached yet holds its stake
    return out
