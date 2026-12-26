import sys, unittest
sys.path.insert(0, ".")
from fractions import Fraction as F
from tellprice import Market
from tellprice.core import detector_census


class TestTellPrice(unittest.TestCase):
    def setUp(self):
        self.m = Market()

    def test_shares_sum_below_one(self):
        m = self.m
        for th in (0, 2):
            w1, w2 = m.weight(7, th), m.weight(9, th)
            self.assertLess(w1 + w2, m.w0 + w1 + w2)
            p1, p2 = m.profits(7, 9, th)
            self.assertEqual(p1, m.price(7) * w1 / (m.w0 + w1 + w2))

    def test_comp_is_nash(self):
        for th in (0, 1, 2, 3):
            k1, k2 = self.m.comp(th)
            self.assertIn(k1, self.m.br1(k2, th))
            self.assertIn(k2, self.m.br2(k1, th))

    def test_mono_joint_dominates_comp(self):
        for th in (0, 1, 2, 3):
            self.assertGreaterEqual(
                self.m.mono(th)[1], sum(self.m.profits(*self.m.comp(th), th)))

    def test_passthrough_ratio_at_least_two(self):
        for d in (1, 2, 3):
            pt = self.m.passthrough(d)
            self.assertGreaterEqual(pt["mono"], 2 * pt["comp"])

    def test_myopic_separating_equals_comp(self):
        # zero-patience separating fixed point = per-state Nash, index 0
        for d in (1, 2):
            eqs = self.m.myopic(d)
            self.assertEqual(len(eqs), 1)
            e = eqs[0]
            self.assertEqual((e[0], e[2]), self.m.comp(0))
            self.assertEqual((e[1], e[3]), self.m.comp(d))
            pi = self.m.expected_profits(*e, d)
            self.assertEqual(self.m.collusion_index(sum(pi), d), 0)

    def test_myopic_price_fully_informative_yet_not_collusive(self):
        e = self.m.myopic(2)[0]
        guess, mi = self.m.info_measures(e[2], e[3], 2)
        self.assertEqual(guess, 1)
        self.assertAlmostEqual(mi, 0.6931471805599453, places=12)

    def test_scramble_hurts_myopic(self):
        e = self.m.myopic(2)[0]
        sl = self.m.scramble_loss(*e, 2)
        self.assertGreater(sl["swap_loss"], 0)
        self.assertGreater(sl["placebo_loss"], 0)
        self.assertGreater(sl["swap_loss"], sl["placebo_loss"])

    def test_bayes_price_uninformative_and_advantage_negative(self):
        (k10, k1d, k2), = self.m.bayes(2)
        guess, mi = self.m.info_measures(k2, k2, 2)
        self.assertEqual((guess, mi), (F(1, 2), 0.0))
        pi1, pi2 = self.m.expected_profits(k10, k1d, k2, k2, 2)
        self.assertLess(pi1, pi2)  # informed firm earns less here
        idx = self.m.collusion_index(pi1 + pi2, 2)
        self.assertLess(idx, 0)

    def test_advantage_sign_flips_with_prior(self):
        for prior in (F(1, 4), F(3, 4)):
            mm = Market(prior=prior)
            (k10, k1d, k2), = mm.bayes(2)
            pi1, pi2 = mm.expected_profits(k10, k1d, k2, k2, 2)
            self.assertGreater(pi1, pi2)

    def test_patient_pbe_pooling_only_at_d1(self):
        pbe = self.m.signaling_pbe(1)
        self.assertTrue(pbe)
        self.assertTrue(all(x["pooling"] for x in pbe))
        # patient MI = 0 < myopic MI: patience hides, myopia reveals
        for x in pbe:
            self.assertEqual(self.m.info_measures(x["k20"], x["k2d"], 1)[1], 0.0)

    def test_pbe_separating_index_positive_rival_gains(self):
        pbe = [x for x in self.m.signaling_pbe(2) if not x["pooling"]]
        self.assertTrue(pbe)
        for x in pbe:
            pi = self.m.expected_profits(x["k10"], x["k1d"],
                                         x["k20"], x["k2d"], 2)
            self.assertGreater(self.m.collusion_index(sum(pi), 2), F(2, 5))
            self.assertGreater(pi[1], pi[0])

    def test_pbe_are_incentive_compatible_on_path(self):
        d = 2
        for x in self.m.signaling_pbe(d):
            cur0 = self.m.profits(x["k10"], x["k20"], 0)[0]
            curd = self.m.profits(x["k1d"], x["k2d"], d)[0]
            # deviation to the other state's price must not pay
            self.assertLessEqual(self.m.profits(x["k1d"], x["k2d"], 0)[0], cur0)
            self.assertLessEqual(self.m.profits(x["k10"], x["k20"], d)[0], curd)

    def test_index_positive_only_with_nash_multiplicity(self):
        for label, mm in (("h1", Market(s=F(1, 2), h=F(1), pmax=8)),
                          ("h12", Market(s=F(7, 10), h=F(1, 2), pmax=14)),
                          ("h14", Market())):
            for d in (1, 2, 3):
                idxs = [mm.collusion_index(sum(mm.expected_profits(*e, d)), d)
                        for e in mm.myopic(d)]
                if len(mm.nash(d)) == 1 and len(mm.nash(0)) == 1:
                    self.assertTrue(all(i == 0 for i in idxs), (label, d, idxs))

    def test_detector_census_false_convictions(self):
        markets = [(Market(a=a, r=r, w0=w0, c=c, s=F(7, 10), h=F(1, 2),
                           pmax=14), dd)
                   for a in (1, 2) for r in (F(3, 2), F(2), F(3))
                   for w0 in (F(1, 2), F(1), F(2)) for c in (F(0), F(1, 2))
                   for dd in (1, 2)]
        rows = detector_census(markets)
        self.assertEqual(len(rows), 90)
        self.assertEqual(sum(r["R1"] for r in rows), 54)
        self.assertEqual(sum(r["R2"] for r in rows), 18)
        # every R2 conviction has an informative price too
        self.assertTrue(all(r["R1"] for r in rows if r["R2"]))

    def test_noisy_signal_kills_advantage_and_separation(self):
        eq0 = self.m.noisy_bayes(2, F(0))[0]
        self.assertNotEqual(eq0["ks0"], eq0["ksd"])
        for eps in (F(1, 5), F(1, 4), F(1, 2)):
            eq = self.m.noisy_bayes(2, eps)[0]
            self.assertEqual(eq["ks0"], eq["ksd"])
            self.assertEqual(eq["pi1"], eq["pi2"])

    def test_shared_information_beats_one_sided_for_informed(self):
        shared = self.m.expected_profits(self.m.comp(0)[0], self.m.comp(2)[0],
                                         self.m.comp(0)[1], self.m.comp(2)[1], 2)
        (k10, k1d, k2), = self.m.bayes(2)
        pi1, _ = self.m.expected_profits(k10, k1d, k2, k2, 2)
        self.assertGreater(shared[0], pi1)

    def test_visible_swap_moves_index_not_transactions(self):
        d = 2
        e = self.m.myopic(d)[0]
        true_idx = self.m.collusion_index(
            sum(self.m.expected_profits(*e, d)), d)
        mono_vis = self.m.expected_profits(e[0], e[1], self.m.mono(0)[0][1],
                                           self.m.mono(d)[0][1], d)
        swap_vis = self.m.expected_profits(e[0], e[1], e[3], e[2], d)
        self.assertEqual(true_idx, 0)
        self.assertGreater(self.m.collusion_index(sum(mono_vis), d), F(1, 3))
        self.assertLess(self.m.collusion_index(sum(swap_vis), d), F(-2, 5))

    def test_delta_threshold_interior(self):
        for th in (0, 1, 2, 3):
            dt = self.m.delta_threshold(th)
            self.assertGreater(dt, F(1, 5))
            self.assertLess(dt, F(1, 2))

    def test_br2_some_belief_covers_endpoints(self):
        for k1 in (5, 8, 11):
            some = self.m._br2_some_belief(k1, 2)
            for mu in (F(0), F(1, 2), F(1)):
                for k in self.m.br2_belief(k1, mu, 2):
                    self.assertIn(k, some)


if __name__ == "__main__":
    unittest.main()
