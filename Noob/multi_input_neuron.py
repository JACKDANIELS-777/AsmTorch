"""Lesson 007 Lab: Implement multi-input neuron dot product and gradients."""


def dot(w: list[float], x: list[float]) -> float:
    #for each neuron go through its inputs x and its weight
    return sum(wi * xi for wi,xi in zip(w,x))


def predict(w: list[float], b: float, x: list[float]) -> float:
   
    return dot(w,x)+b
    


def loss_and_grads(
    w: list[float], b: float, X: list[list[float]], ys: list[float]
) -> tuple[float, list[float], float]:
    n=len(X)
    d = len(w)
    dw = [0.0] * d
    db=0.0

    total_loss=0
    for x,y in zip(X,ys):
        p = predict(w,b,x)
        error = p-y
        total_loss+=error**2
        dp=2*error
        for j in range(d):
           dw[j] += dp * x[j]
        db += dp
    dw = [v / n for v in dw]
    db/=n
    total_loss/=n
    return total_loss,dw,db
   

def train(
    X: list[list[float]], ys: list[float], lr: float = 0.05, epochs: int = 400
) -> tuple[list[float], float, float]:
    w = [0.0] * len(X[0])
    b = 0.0
    for _ in range(epochs):
        loss, dw, db = loss_and_grads(w, b, X, ys)
        for j in range(len(w)):
            w[j] -= lr * dw[j]
        b -= lr * db
    loss, _, _ = loss_and_grads(w, b, X, ys)
    return w, b, loss


def main() -> None:
    X = [[1.0, 0.0, -1.0], [0.0, 2.0, 1.0], [-1.0, 1.0, 2.0], [2.0, -1.0, 0.5], [1.5, 1.5, -0.5]]
    true_w, true_b = [2.0, -1.5, 0.5], 1.0
    ys = [predict(true_w, true_b, x) for x in X]
    w, b, loss = train(X, ys, lr=0.08, epochs=500)
    print(f"Learned w={[round(v, 3) for v in w]}, b={b:.3f}, MSE={loss:.2e}")


if __name__ == "__main__":
    main()