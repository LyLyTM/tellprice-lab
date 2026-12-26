"""Exact discrete logit duopoly: when informative prices look like collusion.

Model (self-formalised from the abstract of arXiv:2612.37828; the paper's
deep-RL continuous-time experiments are NOT reproduced):

- Demand state theta in {0, d}; firm 1 may know theta, firm 2 may not.
- Prices live on a grid: k steps of size h, k = 0..pmax.
- Logit weights are rational by construction: firm i's weight at price
  step k in state theta is  w_i = a * r**theta * s**k  (s < 1 is the
  per-step decay, playing the role of exp(-alpha*h)); the outside option
  has weight w0.  Share_i = w_i / (w0 + w1 + w2), profit_i = (p_i - c)
  * share_i.  Everything is a Fraction; mutual information is the only
  float (logarithms), always paired with an exact guess-accuracy measure.

Regimes compared:
- comp:      both informed, per-state Nash (canonical = lowest-price Nash).
- mono:      joint-profit maximum per state.
- bayes:     simultaneous Bayesian Nash, firm 1 informed, firm 2 not
             (firm 2's single price cannot reveal anything).
- myopic:    repeated play with zero patience: firm 2 best-responds to
             the posterior implied by firm 1's observed price, firm 1
             best-responds to firm 2's current price ignoring that its
             own price teaches firm 2.  Structurally cannot collude.
- signaling: patient firm 1 chooses a strategy anticipating firm 2's
             posterior best response (pure-strategy PBE census).
"""
from fractions import Fraction as F
from itertools import product
import math


class Market:
    def __init__(self, a=F(2), r=F(2), s=F(5, 6), h=F(1, 4), w0=F(1),
                 c=F(0), pmax=24, prior=F(1, 2)):
        self.a, self.r, self.s, self.h = F(a), F(r), F(s), F(h)
        self.w0, self.c, self.pmax, self.prior = F(w0), F(c), pmax, F(prior)
        self.P = list(range(pmax + 1))
        self._w = {}
        self._pi = {}

    # ---- primitives -----------------------------------------------------
    def price(self, k):
        return k * self.h

    def weight(self, k, theta):
        key = (k, theta)
        if key not in self._w:
            self._w[key] = self.a * self.r ** theta * self.s ** k
        return self._w[key]

    def profits(self, k1, k2, theta):
        key = (k1, k2, theta)
        if key not in self._pi:
            w1, w2 = self.weight(k1, theta), self.weight(k2, theta)
            den = self.w0 + w1 + w2
            self._pi[key] = ((self.price(k1) - self.c) * w1 / den,
                             (self.price(k2) - self.c) * w2 / den)
        return self._pi[key]

    def br1(self, k2, theta):
        vals = [(self.profits(k, k2, theta)[0], k) for k in self.P]
        best = max(v for v, _ in vals)
        return [k for v, k in vals if v == best]

    def br2(self, k1, theta):
        vals = [(self.profits(k1, k, theta)[1], k) for k in self.P]
        best = max(v for v, _ in vals)
        return [k for v, k in vals if v == best]

    def br2_belief(self, k1, mu, d):
        """Firm 2 best responses when P(theta=d)=mu, firm1 price step k1."""
        vals = [((1 - mu) * self.profits(k1, k, 0)[1]
                 + mu * self.profits(k1, k, d)[1], k) for k in self.P]
        best = max(v for v, _ in vals)
        return [k for v, k in vals if v == best]

    # ---- full-information benchmarks ------------------------------------
    def nash(self, theta):
        return [(k1, k2) for k1 in self.P for k2 in self.P
                if k1 in self.br1(k2, theta) and k2 in self.br2(k1, theta)]

    def comp(self, theta):
        """Canonical competitive outcome: lowest-price Nash."""
        ns = self.nash(theta)
        return min(ns, key=lambda t: (t[0] + t[1], t)) if ns else None

    def mono(self, theta):
        best = max(sum(self.profits(k1, k2, theta))
                   for k1 in self.P for k2 in self.P)
        opts = [(k1, k2) for k1 in self.P for k2 in self.P
                if sum(self.profits(k1, k2, theta)) == best]
        return min(opts, key=lambda t: (t[0] + t[1], t)), best, opts

    def passthrough(self, d):
        """Price change 0->d under comp vs mono (firm 1, canonical)."""
        c0, cd = self.comp(0), self.comp(d)
        m0, md = self.mono(0)[0], self.mono(d)[0]
        return {
            "comp": self.price(cd[0]) - self.price(c0[0]),
            "mono": self.price(md[0]) - self.price(m0[0]),
            "comp_prices": (self.price(c0[0]), self.price(cd[0])),
            "mono_prices": (self.price(m0[0]), self.price(md[0])),
        }

    # ---- asymmetric information ------------------------------------------
    def bayes(self, d):
        """Simultaneous Bayesian Nash: (k1(0), k1(d), k2) triples."""
        out = []
        mu = self.prior
        for k2 in self.P:
            for k10 in self.br1(k2, 0):
                for k1d in self.br1(k2, d):
                    def e2(kk):
                        return ((1 - mu) * self.profits(k10, kk, 0)[1]
                                + mu * self.profits(k1d, kk, d)[1])
                    if all(e2(k2) >= e2(kk) for kk in self.P):
                        out.append((k10, k1d, k2))
        return out

    def myopic(self, d):
        """Zero-patience repeated fixed points.

        Firm 1 strategy (k10, k1d); firm 2 responds to the posterior the
        observed price implies.  Firm 1 best-responds to firm 2's price
        in that state, ignoring the teaching effect (zero patience).
        Returns list of (k10, k1d, k20, k2d)."""
        out = []
        mu = self.prior
        for k10, k1d in product(self.P, repeat=2):
            if k10 == k1d:
                resp = self.br2_belief(k10, mu, d)
                pairs = [(k2, k2) for k2 in resp]
            else:
                pairs = [(k20, k2d) for k20 in self.br2(k10, 0)
                         for k2d in self.br2(k1d, d)]
            for k20, k2d in pairs:
                if k10 in self.br1(k20, 0) and k1d in self.br1(k2d, d):
                    out.append((k10, k1d, k20, k2d))
        return out

    def _br2_some_belief(self, k1, d):
        """Prices that are firm-2 best responses for some belief mu in
        [0,1] (upper envelope of lines; candidate mus are crossings)."""
        lines = {k: (self.profits(k1, k, 0)[1], self.profits(k1, k, d)[1])
                 for k in self.P}
        cand = {F(0), F(1)}
        ks = self.P
        for i, ka in enumerate(ks):
            for kb in ks[i + 1:]:
                a0, ad = lines[ka]
                b0, bd = lines[kb]
                den = (ad - a0) - (bd - b0)
                if den:
                    mu = (b0 - a0) / den
                    if 0 <= mu <= 1:
                        cand.add(mu)
        ok = set()
        for mu in cand:
            ok.update(self.br2_belief(k1, mu, d))
        # also midpoints between consecutive candidates (envelope interior)
        cs = sorted(cand)
        for x, y in zip(cs, cs[1:]):
            ok.update(self.br2_belief(k1, (x + y) / 2, d))
        return sorted(ok)

    def signaling_pbe(self, d):
        """Pure-strategy PBE census for patient firm 1.

        For each strategy (k10, k1d), on-path firm-2 responses are Bayes
        best responses; each off-path price can be answered by any price
        that is a best response under some belief, chosen to deter
        deviation.  Returns list of dicts with strategy, on-path
        responses (chosen to maximise firm 1 ex-ante profit among
        deterring combinations is NOT assumed; all on-path response
        combos that admit deterrence are listed)."""
        mu = self.prior
        some_br = {k1: self._br2_some_belief(k1, d) for k1 in self.P}
        out = []
        for k10, k1d in product(self.P, repeat=2):
            if k10 == k1d:
                on = [(k2, k2) for k2 in self.br2_belief(k10, mu, d)]
            else:
                on = [(k20, k2d) for k20 in self.br2(k10, 0)
                      for k2d in self.br2(k1d, d)]
            for k20, k2d in on:
                cur = {0: self.profits(k10, k20, 0)[0],
                       d: self.profits(k1d, k2d, d)[0]}
                resp = {k10: k20, k1d: k2d}
                ok = True
                for kp in self.P:
                    if kp in resp:
                        # deviation to the other state's price
                        for th in (0, d):
                            if self.profits(kp, resp[kp], th)[0] > cur[th]:
                                ok = False
                        continue
                    # need an off-path response deterring both states
                    if not any(all(self.profits(kp, kr, th)[0] <= cur[th]
                                   for th in (0, d))
                               for kr in some_br[kp]):
                        ok = False
                        break
                if ok:
                    out.append({"k10": k10, "k1d": k1d,
                                "k20": k20, "k2d": k2d,
                                "pooling": k10 == k1d})
        return out

    # ---- measurement ------------------------------------------------------
    def expected_profits(self, k10, k1d, k20, k2d, d):
        mu = self.prior
        p0 = self.profits(k10, k20, 0)
        pd = self.profits(k1d, k2d, d)
        return ((1 - mu) * p0[0] + mu * pd[0],
                (1 - mu) * p0[1] + mu * pd[1])

    def collusion_index(self, joint, d):
        """(joint - comp joint) / (mono joint - comp joint), ex ante."""
        mu = self.prior
        comp_j = sum((1 - mu) * sum(self.profits(*self.comp(0), 0))
                     + mu * sum(self.profits(*self.comp(d), d)) for _ in [0])
        mono_j = (1 - mu) * self.mono(0)[1] + mu * self.mono(d)[1]
        if mono_j == comp_j:
            return None
        return (joint - comp_j) / (mono_j - comp_j)

    def info_measures(self, k_low, k_high, d):
        """Information theta -> observed price step (k at theta=0, k at d).
        Exact: P(correct guess).  Float: mutual information in nats."""
        mu = float(self.prior)
        if k_low == k_high:
            guess = max(self.prior, 1 - self.prior)
            return guess, 0.0
        return F(1), -(mu * math.log(mu) + (1 - mu) * math.log(1 - mu))

    def scramble_loss(self, k10, k1d, k20, k2d, d):
        """Firm-2 expected profit loss when its response is swapped
        (answers the wrong state) or replaced by the prior response."""
        mu = self.prior
        base = self.expected_profits(k10, k1d, k20, k2d, d)[1]
        swapped = ((1 - mu) * self.profits(k10, k2d, 0)[1]
                   + mu * self.profits(k1d, k20, d)[1])
        prior_resp = {}
        for k1 in (k10, k1d):
            prior_resp[k1] = min(self.br2_belief(k1, mu, d))
        placebo = ((1 - mu) * self.profits(k10, prior_resp[k10], 0)[1]
                   + mu * self.profits(k1d, prior_resp[k1d], d)[1])
        return {"swap_loss": base - swapped, "placebo_loss": base - placebo}

    def delta_threshold(self, theta):
        """Grim-trigger patience needed to sustain mono prices in state
        theta: delta* = (dev - mono) / (dev - comp) per firm (symmetric
        canonical mono price)."""
        km = self.mono(theta)[0][0]
        kc = self.comp(theta)[0]
        pi_mono = self.profits(km, km, theta)[0]
        pi_comp = self.profits(kc, kc, theta)[0]
        dev = max(self.profits(k, km, theta)[0] for k in self.P)
        if dev == pi_comp:
            return None
        return (dev - pi_mono) / (dev - pi_comp)

    def noisy_bayes(self, d, eps):
        """Firm 1 sees a signal correct w.p. 1-eps; simultaneous play.
        Returns equilibria (k1(sig0), k1(sigd), k2) and ex-ante profits
        of the first equilibrium found per k2 (all listed)."""
        eps = F(eps)
        mu = self.prior
        # posterior P(theta=d | signal)
        post = {}
        for sig in (0, d):
            num = mu * ((1 - eps) if sig == d else eps)
            den = num + (1 - mu) * (eps if sig == d else (1 - eps))
            post[sig] = num / den if den else mu
        out = []
        for k2 in self.P:
            brs = {}
            for sig in (0, d):
                vals = [((1 - post[sig]) * self.profits(k, k2, 0)[0]
                         + post[sig] * self.profits(k, k2, d)[0], k)
                        for k in self.P]
                best = max(v for v, _ in vals)
                brs[sig] = [k for v, k in vals if v == best]
            for ks0 in brs[0]:
                for ksd in brs[d]:
                    def e2(kk):
                        tot = F(0)
                        for th, wth in ((0, 1 - mu), (d, mu)):
                            for sig, k1 in ((0, ks0), (d, ksd)):
                                p_sig = (1 - eps) if sig == th else eps
                                tot += wth * p_sig * self.profits(k1, kk, th)[1]
                        return tot
                    if all(e2(k2) >= e2(kk) for kk in self.P):
                        # ex-ante profits
                        e1 = F(0)
                        for th, wth in ((0, 1 - mu), (d, mu)):
                            for sig, k1 in ((0, ks0), (d, ksd)):
                                p_sig = (1 - eps) if sig == th else eps
                                e1 += wth * p_sig * self.profits(k1, k2, th)[0]
                        out.append({"ks0": ks0, "ksd": ksd, "k2": k2,
                                    "pi1": e1, "pi2": e2(k2)})
        return out


def detector_census(markets_ds):
    """Naive-detector false convictions on zero-patience (myopic) play.

    markets_ds: iterable of (Market, d).  For each, take every myopic
    fixed point and test naive rules a regulator might use:
      R1: firm-2 price informative (guess accuracy > prior) => 'signalling'
      R2: collusion index > 1/10
      R3: firm-1 pass-through > competitive pass-through
      R4: joint profit above competitive joint profit
    All are false convictions by construction (zero patience)."""
    rows = []
    for m, d in markets_ds:
        pt = m.passthrough(d)
        for (k10, k1d, k20, k2d) in m.myopic(d):
            pi1, pi2 = m.expected_profits(k10, k1d, k20, k2d, d)
            guess, mi = m.info_measures(k20, k2d, d)
            idx = m.collusion_index(pi1 + pi2, d)
            rows.append({
                "d": d, "pooling": k10 == k1d,
                "guess": guess, "mi": mi, "index": idx,
                "pt1": m.price(k1d) - m.price(k10),
                "pt_comp": pt["comp"],
                "R1": guess > max(m.prior, 1 - m.prior),
                "R2": idx is not None and idx > F(1, 10),
                "R3": m.price(k1d) - m.price(k10) > pt["comp"],
                "R4": idx is not None and idx > 0,
                "pi1": pi1, "pi2": pi2,
            })
    return rows
