def critical_lr(xs: list[float]) -> float:
    """Return the stability limit lr_max = 1 / mean(x^2) beyond which 1D GD diverges."""
    # TODO: Compute mean(x^2) and return 1.0 / mean_x2
    c = sum([x*x for x in xs])/len(xs)
    critical_lr = 1/c
    return critical_lr
  

def run_trajectory(
    xs: list[float], ys: list[float], lr: float, steps: int = 25, w_init: float = 0.0
) -> list[float]:
    w = w_init
    n = len(xs)
    losses = []
    for _ in range(steps):
        loss = sum((w * x - y) ** 2 for x, y in zip(xs, ys)) / n
        losses.append(loss)
        if loss > 1e12:
            break
        dw = sum(2.0 * (w * x - y) * x for x, y in zip(xs, ys)) / n
        w -= lr * dw
    return losses


def classify_regime(losses: list[float]) -> str:
    if losses[-1] > losses[0]:
        return "diverging"
    if losses[-1] < 1e-4 * losses[0]:
        return "converged"
    return "slow"

def main() -> None:
    xs = [1.0, 2.0, 3.0, 4.0]
    ys = [2.5 * x for x in xs]
    lr_max = critical_lr(xs)
    for name, lr in [("too_small", 0.002), ("optimal", lr_max * 0.45), ("diverging", lr_max * 1.15)]:
        hist = run_trajectory(xs, ys, lr, steps=25)
        print(f"  {name:10s} (lr={lr:.4f}): start={hist[0]:.3f} -> end={hist[-1]:.3e} [{classify_regime(hist)}]")


if __name__ == "__main__":
    main()