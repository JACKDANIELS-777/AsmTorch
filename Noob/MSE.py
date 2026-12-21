def mse_loss_and_grads(
    w: float, b: float, xs: list[float], ys: list[float]
) -> tuple[float, float, float]:
    n = len(xs)
    total_loss = 0.0
    dw = 0.0
    db = 0.0
    for x, y in zip(xs, ys):
        p = w * x + b
        err = p - y
        total_loss += err ** 2
        dp = 2.0 * err / n
        dw += dp * x
        db += dp
    return total_loss / n, dw, db
    
    
def mse_loss_and_grads2(w: float, b: float, xs: list[float], ys: list[float]
) -> tuple[float, float, float]:
    n = len(xs)
    dw = 0.0
    db = 0.0
    total_loss = 0.0
    for x,y in zip(xs,ys):
        p = w*x+b
        error = p-y
        total_loss+=error*error
        dp = 2*error
        dw += dp*x
        db += dp
    dw/=n
    db/=n
    return total_loss/n, dw,db 


def train(
    xs: list[float], ys: list[float], lr: float = 0.05, epochs: int = 300
) -> tuple[float, float, float]:
    w, b = 0.0, 0.0
    loss = 0.0
    for _ in range(epochs):
        loss, dw, db = mse_loss_and_grads(w, b, xs, ys)
        w -= lr * dw
        b -= lr * db
    loss, _, _ = mse_loss_and_grads(w, b, xs, ys)
    return w, b, loss


def main() -> None:
    xs = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    ys = [3.0 * x - 1.5 for x in xs]
    w, b, loss = train(xs, ys, lr=0.05, epochs=300)
    print(f"Learned: w={w:.4f} (true 3.0), b={b:.4f} (true -1.5), MSE={loss:.8f}")


if __name__ == "__main__":
    main()