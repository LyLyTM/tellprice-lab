"""10 exact tables for tellprice-lab. Run: python3 benchmarks/run.py"""
import sys, time
sys.path.insert(0, ".")
from fractions import Fraction as F
from tellprice import Market
from tellprice.core import detector_census


def dec(x, n=4):
    return f"{float(x):.{n}f}"


def main():
    t0 = time.time()
    m = Market()  # a=2 r=2 s=5/6 h=1/4 w0=1 c=0

    print("== 1. Pass-through: competitive vs joint monopoly ==")
    print("d  comp prices      comp PT   mono prices      mono PT   ratio")
    for d in (1, 2, 3):
        pt = m.passthrough(d)
        ratio = pt["mono"] / pt["comp"] if pt["comp"] else None
        print(d, [str(x) for x in pt["comp_prices"]], str(pt["comp"]),
              [str(x) for x in pt["mono_prices"]], str(pt["mono"]),
              str(ratio))
    print("Nash multiplicity by theta:",
          {th: len(m.nash(th)) for th in (0, 1, 2, 3)},
          "mono multiplicity:", {th: len(m.mono(th)[2]) for th in (0, 1, 2, 3)})

    print("\n== 2. Regimes at d=2 (ex-ante profits, index, info in p2) ==")
    d = 2
    comp_pi = m.expected_profits(m.comp(0)[0], m.comp(d)[0],
                                 m.comp(0)[1], m.comp(d)[1], d)
    print("comp      pi", [dec(x) for x in comp_pi], "idx 0")
    for e in m.bayes(d):
        pi = m.expected_profits(e[0], e[1], e[2], e[2], d)
        print("bayes     ", e, "pi", [dec(x) for x in pi],
              "idx", dec(m.collusion_index(sum(pi), d)),
              "advantage pi1-pi2", dec(pi[0] - pi[1]))
    for e in m.myopic(d):
        pi = m.expected_profits(*e, d)
        g, mi = m.info_measures(e[2], e[3], d)
        print("myopic    ", e, "pi", [dec(x) for x in pi],
              "idx", dec(m.collusion_index(sum(pi), d)),
              "guess", str(g), "MI", round(mi, 4))
    pbe = m.signaling_pbe(d)
    pool = [x for x in pbe if x["pooling"]]
    sep = [x for x in pbe if not x["pooling"]]
    print(f"signaling PBE: {len(pbe)} total, {len(pool)} pooling, {len(sep)} separating")
    for label, group in (("pool", pool), ("sep", sep)):
        if group:
            pis = [m.expected_profits(x["k10"], x["k1d"], x["k20"], x["k2d"], d)
                   for x in group]
            idxs = [m.collusion_index(sum(p), d) for p in pis]
            print(f"  {label}: pi1 [{dec(min(p[0] for p in pis))},"
                  f"{dec(max(p[0] for p in pis))}] pi2 "
                  f"[{dec(min(p[1] for p in pis))},{dec(max(p[1] for p in pis))}]"
                  f" idx [{dec(min(idxs))},{dec(max(idxs))}]")

    print("\n== 3. Patient vs zero-patience information (MI of p2, nats) ==")
    for d in (1, 2, 3):
        my = m.myopic(d)
        my_mi = [m.info_measures(e[2], e[3], d)[1] for e in my]
        pbe = m.signaling_pbe(d)
        pbe_mi = [m.info_measures(x["k20"], x["k2d"], d)[1] for x in pbe]
        print(f"d={d} myopic MI {sorted(set(round(x,4) for x in my_mi))} "
              f"({len(my)} eq) | PBE MI {sorted(set(round(x,4) for x in pbe_mi))} "
              f"({len(pbe)} eq, {sum(x['pooling'] for x in pbe)} pooling)")

    print("\n== 4. Scramble / placebo damage to firm 2 ==")
    for d in (1, 2, 3):
        for e in m.myopic(d):
            sl = m.scramble_loss(*e, d)
            print(f"d={d} myopic {e} swap_loss {dec(sl['swap_loss'])} "
                  f"placebo_loss {dec(sl['placebo_loss'])}")
        pbe = m.signaling_pbe(d)
        if pbe:
            best = max(pbe, key=lambda x: sum(m.expected_profits(
                x["k10"], x["k1d"], x["k20"], x["k2d"], d)))
            sl = m.scramble_loss(best["k10"], best["k1d"],
                                 best["k20"], best["k2d"], d)
            print(f"d={d} best-joint PBE pooling={best['pooling']} "
                  f"swap_loss {dec(sl['swap_loss'])} "
                  f"placebo_loss {dec(sl['placebo_loss'])}")

    print("\n== 5. Naive-detector census on zero-patience play (false convictions) ==")
    markets = []
    for a in (1, 2):
        for r in (F(3, 2), F(2), F(3)):
            for w0 in (F(1, 2), F(1), F(2)):
                for c in (F(0), F(1, 2)):
                    for dd in (1, 2):
                        markets.append((Market(a=a, r=r, w0=w0, c=c,
                                               s=F(7, 10), h=F(1, 2), pmax=14), dd))
    rows = detector_census(markets)
    print(f"{len(markets)} markets, {len(rows)} myopic equilibria, "
          f"{sum(r['pooling'] for r in rows)} pooling")
    for rule, desc in (("R1", "p2 informative => signalling"),
                       ("R2", "collusion index > 1/10"),
                       ("R3", "firm1 pass-through > competitive"),
                       ("R4", "joint profit > competitive")):
        print(f"  {rule} {desc}: {sum(r[rule] for r in rows)}/{len(rows)}")
    idx = [r["index"] for r in rows if r["index"] is not None]
    print(f"  index min {dec(min(idx))} mean {dec(sum(idx)/len(idx))} max {dec(max(idx))}")

    print("\n== 6. Where does the myopic index > 0 come from? (grid fineness) ==")
    for label, mm in (("h=1   s=1/2", Market(s=F(1, 2), h=F(1), pmax=8)),
                      ("h=1/2 s=7/10", Market(s=F(7, 10), h=F(1, 2), pmax=14)),
                      ("h=1/4 s=5/6", Market())):
        for d in (1, 2, 3):
            eqs = mm.myopic(d)
            idxs = [mm.collusion_index(sum(mm.expected_profits(*e, d)), d)
                    for e in eqs]
            print(f"{label} d={d} myopic eq {len(eqs)} idx "
                  f"{[dec(i) for i in idxs]} Nash mult theta=d: {len(mm.nash(d))}")

    print("\n== 7. One-sided information advantage (bayes, d=2, noise eps) ==")
    for eps in (F(0), F(1, 20), F(1, 10), F(1, 5), F(1, 4), F(1, 2)):
        eqs = m.noisy_bayes(2, eps)
        for e in eqs:
            print(f"eps={str(eps):>5} strategy ({e['ks0']},{e['ksd']}) k2={e['k2']} "
                  f"pi1 {dec(e['pi1'])} pi2 {dec(e['pi2'])} adv {dec(e['pi1']-e['pi2'])}")
    shared = m.expected_profits(m.comp(0)[0], m.comp(2)[0],
                                m.comp(0)[1], m.comp(2)[1], 2)
    print(f"shared information (comp) pi each {dec(shared[0])}")

    print("\n== 8. Visible-price swap: detector index from seen prices only ==")
    d = 2
    e = m.myopic(d)[0]
    pi = m.expected_profits(*e, d)
    print(f"myopic transactions {e} true idx {dec(m.collusion_index(sum(pi), d))}")
    for label, vis in (("seen = true", (e[2], e[3])),
                       ("seen = mono price", (m.mono(0)[0][1], m.mono(d)[0][1])),
                       ("seen = swapped states", (e[3], e[2])),
                       ("seen = comp price", (m.comp(0)[1], m.comp(d)[1]))):
        fake = m.expected_profits(e[0], e[1], vis[0], vis[1], d)
        print(f"  {label}: detector idx {dec(m.collusion_index(sum(fake), d))}")

    print("\n== 9. Patience needed to sustain monopoly (grim trigger delta*) ==")
    for th in (0, 1, 2, 3):
        print(f"theta={th} delta* {dec(m.delta_threshold(th))} "
              f"mono price {m.price(m.mono(th)[0][0])} comp price {m.price(m.comp(th)[0])}")

    print("\n== 10. Prior / cost / outside-option sensitivity (d=2) ==")
    for label, mm in (("prior 1/4", Market(prior=F(1, 4))),
                      ("prior 3/4", Market(prior=F(3, 4))),
                      ("cost 1/2", Market(c=F(1, 2))),
                      ("cost 1", Market(c=F(1))),
                      ("w0 1/4", Market(w0=F(1, 4))),
                      ("w0 4", Market(w0=F(4))),
                      ("a 1", Market(a=F(1))),
                      ("a 8", Market(a=F(8)))):
        my = mm.myopic(2)
        pbe = mm.signaling_pbe(2)
        b = mm.bayes(2)
        adv = None
        if b:
            p = mm.expected_profits(b[0][0], b[0][1], b[0][2], b[0][2], 2)
            adv = dec(p[0] - p[1])
        print(f"{label:>10} bayes adv {adv} myopic eq {len(my)} "
              f"PBE {len(pbe)} ({sum(x['pooling'] for x in pbe)} pooling)")

    print(f"\n(total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
