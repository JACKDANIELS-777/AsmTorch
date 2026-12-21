
def forward_loss(w: float, x: float, y: float) -> tuple[float, float, float]:
    p = w * x
    error = p - y
    loss = error ** 2
    return p, error, loss


def backward_w(w: float, x: float, y: float) -> float:
    return 2.0*(w*x-y)*x

def gd_step(w: float, x: float, y: float, lr: float = 0.05) -> tuple[float, float, float]:
    _, _, loss_before = forward_loss(w, x, y)
    dw = backward_w(w,x,y)
    w -= lr*dw
    _, _, loss_after = forward_loss(w_new, x, y)
    return w,loss_before,loss_after


def main() -> None:
    w, x, y, lr = 1.0, 2.0, 6.0, 0.1
    w_new, l0, l1 = gd_step(w, x, y, lr)
    print(f"w: {w:.4f} -> {w_new:.4f} | loss: {l0:.4f} -> {l1:.4f}")


if __name__ == "__main__":
    main()