

def forward_loss(w: float, x: float, y: float) -> tuple[float, float, float]:
    p = w * x
    error = p - y
    loss = error ** 2
    return p, error, loss


def numerical_grad_w(w: float, x: float, y: float, h: float = 1e-6) -> float:
    """Estimate dL/dw using central finite differences: (L(w+h) - L(w-h)) / (2h)."""
    # TODO: Evaluate forward_loss at (w + h) and (w - h), then return (L+ - L-) / (2 * h)
    loss_plus = forward_loss(w+h,x,y)[2]
    loss_minus = forward_loss(w-h,x,y)[2]
    grad = (loss_plus-loss_minus)/2.0*h
    return grad
 

def main() -> None:
    w, x, y = 1.5, 2.0, 6.0
    _, _, loss = forward_loss(w, x, y)
    g_num = numerical_grad_w(w, x, y)
    print(f"w={w:.2f}, loss={loss:.4f}, numerical dL/dw={g_num:.6f}")


if __name__ == "__main__":
    main()