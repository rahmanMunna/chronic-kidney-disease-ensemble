"""
Grey Wolf Optimizer (Mirjalili et al., 2014).

Each wolf is a candidate solution (a vector of hyperparameters).
The three best wolves - alpha, beta, delta - lead the pack; every other wolf
moves toward a position estimated from those three leaders.
The coefficient `a` decreases linearly 2 -> 0, so the search shifts from
exploration (large steps) to exploitation (fine steps around the best region).

fitness_fn(position, iteration, wolf_index) -> float  (lower is better)
on_iter(record_dict) is called after every iteration (for logging).
"""
import numpy as np


def gwo(fitness_fn, lower, upper, n_wolves=20, max_iter=40, seed=42,
        on_iter=None, verbose=True):
    rng = np.random.default_rng(seed)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    dim = len(lower)

    # iteration 0 = random initial pack
    wolves = rng.uniform(lower, upper, size=(n_wolves, dim))
    fitness = np.array([fitness_fn(w, 0, i) for i, w in enumerate(wolves)])

    def leaders():
        idx = np.argsort(fitness)
        return [(wolves[i].copy(), fitness[i]) for i in idx[:3]]

    (alpha, f_a), (beta, f_b), (delta, f_d) = leaders()
    curve = []

    def report(t, a):
        rec = {"iteration": t, "a": a, "alpha_fitness": f_a, "beta_fitness": f_b,
               "delta_fitness": f_d, "pack_mean_fitness": float(fitness.mean()),
               "pack_worst_fitness": float(fitness.max()), "alpha_position": alpha.copy()}
        if on_iter:
            on_iter(rec)
        if verbose:
            print(f"  GWO iter {t:3d}/{max_iter}  a = {a:.3f}  alpha = {f_a:.5f}  "
                  f"beta = {f_b:.5f}  delta = {f_d:.5f}  pack mean = {fitness.mean():.5f}")

    report(0, 2.0)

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
            fitness[i] = fitness_fn(wolves[i], t + 1, i)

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
        report(t + 1, a)

    return alpha, f_a, curve
