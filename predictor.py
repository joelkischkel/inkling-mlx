"""Online-learning expert predictor for prefetching (which experts will the NEXT layer pass route to?).

One small linear scorer per layer pass p (48 per token for Inkling: layers 0-5, 6-17 x3, 18-23), in the router's own
form:  score = sigmoid(h_p @ W_p.T) + b_p   (h_p = this pass's MoE input, 2304 -> 128 experts).
Warm start: W_p, b_p = the NEXT pass's router weights + correction bias -> starts as exactly the old heuristic
("run the next router on the current hidden state"); learning can only move it from there.
Learning: one pass later the true experts are known -> one normalized gradient step (squared error on the scores,
NLMS-style step size) on W_p, b_p. Labels are free and arrive every pass, so it keeps adapting to the conversation.
Only affects WHAT is prefetched; the real router still decides what is computed -> output never changes.
NumPy on the CPU: ~20 us per predict, ~40 us per update (2304 x 128).
"""
import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class ExpertPredictor:
    def __init__(self, routers, order, k_predict=8, lr=0.05, learn=True):
        """routers: {layer: (gate_weight [E, D], correction_bias [E])}; order: layer of each pass (len P)."""
        self.order, self.P = list(order), len(order)
        nxt = [self.order[(p + 1) % self.P] for p in range(self.P)]
        self.W = [np.array(routers[l][0], np.float32) for l in nxt]   # copies: learning never touches the model
        self.b = [np.array(routers[l][1], np.float32) for l in nxt]
        self.k, self.lr, self.learn = k_predict, lr, learn
        self._last = None  # (pass, h, z, s) of the latest prediction, waiting for its label
        self.updates = 0
        self._w0 = [w.copy() for w in self.W]  # warm start, to report how far learning has moved the weights
        self._w0_norm = [float(np.linalg.norm(w)) for w in self.W]

    def stats(self):
        """For the cockpit: learning steps and weight drift from the warm start (relative, averaged over passes)."""
        # ponytail: reads the weights while the engine may be updating them; a sample can be slightly stale, never wrong
        drift = float(np.mean([np.linalg.norm(w - w0) / n for w, w0, n in zip(self.W, self._w0, self._w0_norm)]))
        return {"mode": f"learned top-{self.k}" if self.learn else f"router top-{self.k}", "updates": self.updates,
                "drift_pct": round(100 * drift, 3), "lr": self.lr}

    def predict(self, p, h, exclude=()):
        """Experts expected at pass p+1, given the MoE input h of pass p (1-D float array).

        exclude: experts already cached for that layer. Ranking only the uncached ones aims every prefetch at a
        real miss (plain top-k mostly names experts that are resident anyway and so prefetches only 1-2).
        """
        z = self.W[p] @ h
        s = _sigmoid(z) + self.b[p]
        self._last = (p, h, z, s)
        if len(exclude):
            s = s.copy(); s[np.fromiter(exclude, int)] = -np.inf
        k = min(self.k, int(np.isfinite(s).sum()))
        return np.argpartition(-s, k - 1)[:k] if k > 0 else np.array([], int)

    def observe(self, p_next, experts):
        """True experts of pass p_next (= the pass the last prediction was for): one online learning step."""
        if not self.learn or self._last is None or (self._last[0] + 1) % self.P != p_next:
            return
        p, h, z, s = self._last
        y = np.zeros_like(s); y[np.asarray(experts, int)] = 1.0
        err = s - y                                    # d/ds of 0.5 * ||s - y||^2
        g = err * _sigmoid(z) * (1 - _sigmoid(z))      # through the sigmoid
        step = self.lr / (float(h @ h) + 1e-6)         # normalized: stable whatever the activation scale
        self.W[p] -= step * np.outer(g, h)
        self.b[p] -= self.lr * 0.1 * err
        self._last = None
        self.updates += 1


if __name__ == "__main__":  # self-check: warm start == router heuristic, and learning reduces error on a fixed mapping
    rng = np.random.default_rng(0)
    E, D = 16, 32
    routers = {l: (rng.normal(0, 0.3, (E, D)), rng.normal(0, 0.01, E)) for l in range(3)}
    pr = ExpertPredictor(routers, order=[0, 1, 2], k_predict=4, lr=0.5)
    h = rng.normal(size=D)
    W1, b1 = routers[1]
    want = set(np.argpartition(-(_sigmoid(W1 @ h) + b1), 3)[:4])
    assert set(pr.predict(0, h)) == want, "warm start must equal running the next router"
    target = [0, 1, 2, 3]  # a fixed truth the router does not predict
    before = len(set(pr.predict(0, h)) & set(target))
    for _ in range(300):
        pr.predict(0, h); pr.observe(1, target)
    after = len(set(pr.predict(0, h)) & set(target))
    assert after >= before and after == 4, (before, after)
    print(f"self-check ok: warm start = router heuristic; learned target overlap {before}/4 -> {after}/4")
