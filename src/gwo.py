"""
Grey Wolf Optimizer (Mirjalili et al., 2014).

Each wolf is a candidate solution (a vector of hyperparameters).
The three best wolves - alpha, beta, delta - lead the pack; every other wolf
moves toward a position estimated from those three leaders.
The coefficient `a` decreases linearly 2 -> 0, so the search shifts from
exploration (large steps) to exploitation (fine steps around the best region).
"""
import numpy as np


def gwo(fitness_fn, lower, upper, n_wolves=20, max_iter=40, seed=42, verbose=True):
    rng = np.random.default_rng(seed)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    dim = len(lower)

    wolves = rng.uniform(lower, upper, size=(n_wolves, dim))
    fitness = np.array([fitness_fn(w) for w in wolves])

    def leaders():
        idx = np.argsort(fitness)
        return [(wolves[i].copy(), fitness[i]) for i in idx[:3]]

    (alpha, f_a), (beta, f_b), (delta, f_d) = leaders()
    curve = []

    for t in range(max_iter):
        a = 2 - t * (2 / max_iter)
        for i in range(n_wolves):
            new_pos = np.zeros(dim)
            for leader in (alpha, beta, delta):
                r1, r2 = rng.random(dim), rng.random(dim)
                A = 2 * a * r1 - a
                Cc = 2 * r2
                D = np.abs(Cc * leader - wolves[i])
                new_pos += leader - A * D
            wolves[i] = np.clip(new_pos / 3, lower, upper)
            fitness[i] = fitness_fn(wolves[i])

        # update leaders (keep the best ever found)
        cand = leaders() + [(alpha, f_a), (beta, f_b), (delta, f_d)]
        cand.sort(key=lambda x: x[1])
        uniq = []
        for pos, f in cand:
            if not any(np.allclose(pos, u[0]) for u in uniq):
                uniq.append((pos, f))
            if len(uniq) == 3:
                break
        while len(uniq) < 3:
            uniq.append(uniq[-1])
        (alpha, f_a), (beta, f_b), (delta, f_d) = uniq

        curve.append(f_a)
        if verbose:
            print(f"  GWO iter {t + 1:3d}/{max_iter}  best fitness = {f_a:.5f}")

    return alpha, f_a, curve
