
def forward_loss(w: float, x: float, y: float) -> tuple[float, float, float]:
    p = w*x
    error = p-y
    loss = p**2
    return p,error,loss

def main() -> None:
    x, y = 2.0, 6.0
    for w in (0.5, 2.0, 3.0):
        p, err, loss = forward_loss(w, x, y)
        print(f"w={w:.2f} -> p={p:.2f}, error={err:+.2f}, loss={loss:.4f}")


if __name__ == "__main__":
    main()