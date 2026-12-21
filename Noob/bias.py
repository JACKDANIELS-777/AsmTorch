"""Lesson 004 Lab: Add bias b and derive dL/db."""


def forward_loss(w: float, b: float, x: float, y: float) -> tuple[float, float, float]:
    """Forward pass with learnable weight w and bias b."""
    # TODO: Compute p = w * x + b, error = p - y, loss = error ** 2
    p = w*x+b
    error = p-y
    loss = error**2
    return p,error,loss

def backward_wb(w: float, b: float, x: float, y: float) -> tuple[float, float]:
    """Analytical gradients (dL/dw, dL/db)."""
    # TODO: Return (dL/dw, dL/db)
    _, error, _ = forward_loss(w, b, x, y)
    dp = 2.0*error
    dw = dp*x
    db = dp*1.0
    return dw,db
 

def main() -> None:
    w, b = 0.0, 0.0
    x, y, lr = 2.0, 7.0, 0.1
    for step in range(1, 6):
        dw, db = backward_wb(w, b, x, y)
        w -= lr * dw
        b -= lr * db
        _, _, loss = forward_loss(w, b, x, y)
        print(f"step {step}: w={w:.4f}, b={b:.4f}, loss={loss:.6f}")


if __name__ == "__main__":
    main()