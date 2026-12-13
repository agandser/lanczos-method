import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, kronsum
from scipy.linalg import eigh_tridiagonal


def matrix(n):
    D = diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n))
    return kronsum(D, 2 * D, format="csr")


def lanczos(A, steps, eps=1e-8):
    N = A.shape[0]
    steps = min(steps, N)
    Q = np.empty((steps, N))
    a = np.zeros(steps)
    b = np.zeros(steps)
    q = np.random.default_rng(3).normal(size=N)
    Q[0] = q / np.linalg.norm(q)
    history = []

    for j in range(steps):
        w = A @ Q[j]
        if j > 0:
            w -= b[j - 1] * Q[j - 1]
        a[j] = Q[j] @ w
        w -= a[j] * Q[j]

        m = j + 1
        V = Q[:m]
        w -= (V @ w) @ V  # повторная ортогонализация
        b[j] = np.linalg.norm(w)
        end = b[j] < 1e-13 or m == steps

        if m % 25 == 0 or end:
            values, Y = eigh_tridiagonal(
                a[:m], b[:j], select="i", select_range=(0, min(2, j))
            )
            X = V.T @ Y
            r = np.linalg.norm(A @ X - X * values, axis=0)
            history.append((m, *r))
            if end or max(r) < eps:
                break
        Q[m] = w / b[j]

    return values, X, np.array(history)


def exact(n, p, q):
    t = np.pi / (n + 1)
    i = np.arange(1, n + 1)
    value = 6 - 2 * np.cos(p * t) - 4 * np.cos(q * t)
    x = np.outer(np.sin(q * t * i), np.sin(p * t * i))
    return value, 2 * x.ravel() / (n + 1)


if __name__ == "__main__":
    modes = [(1, 1), (2, 1), (1, 2)]
    for n in [25, 50, 100]:
        A = matrix(n)
        values, X, history = lanczos(A, 6 * n)
        print(f"\nN = {n * n}, m = {int(history[-1, 0])}")
        print("   lambda         ошибка λ   ошибка x   невязка")
        for k, (p, q) in enumerate(modes):
            lam, x = exact(n, p, q)
            if X[:, k] @ x < 0:
                X[:, k] *= -1
            error = np.linalg.norm(X[:, k] - x)
            print(f"{values[k]:.12f}  {abs(values[k] - lam):.2e}   "
                  f"{error:.2e}   {history[-1, k + 1]:.2e}")

    print("\n  m       r1         r2         r3")
    for m, r1, r2, r3 in history:
        print(f"{m:3.0f}   {r1:.2e}   {r2:.2e}   {r3:.2e}")

    for k in range(3):
        plt.semilogy(history[:, 0], history[:, k + 1], "o-", label=f"Пара {k + 1}")
    plt.axhline(1e-8, color="black", ls="--", label="Допуск")
    plt.xlabel("Число шагов")
    plt.ylabel("Норма невязки")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    for k, ax in enumerate(axes):
        z = X[:, k].reshape(n, n)
        im = ax.imshow(z, origin="lower", cmap="RdBu_r", vmin=-0.02, vmax=0.02,
                       extent=(0.5, n + 0.5, 0.5, n + 0.5))
        ax.set_title(f"λ{k + 1} = {values[k]:.6f}")
        ax.set_xlabel("i")
        ax.set_ylabel("j")
    fig.colorbar(im, ax=axes, shrink=0.75)
    plt.show()
