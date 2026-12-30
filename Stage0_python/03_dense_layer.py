xs = [
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [2.0, 1.0],
    [3.0, 2.0],
]
ys = [
    [ 3.0, -3.0],
    [-2.0,  2.0],
    [ 0.0,  1.0],
    [ 2.0,  0.0],
    [ 1.0,  3.0],
]

# i = neuron (output), j = input
w = [[0.0, 0.0], [0.0, 0.0]]
b = [0.0, 0.0]

lr = 0.01

for epoch in range(5000):
    n = len(xs)
    total_loss = 0.0
    db = [0.0, 0.0]
    dw = [[0.0, 0.0], [0.0, 0.0]]

    for x, y in zip(xs, ys):
       
        p = [sum(w[i][j] * x[j] for j in range(len(x))) + b[i] for i in range(len(w))]
        
        error = [p[i] - y[i] for i in range(len(p))]
        total_loss += sum(e ** 2 for e in error)

        dp = [2 * e for e in error]
        dw = [[dw[i][j] + dp[i] * x[j] for j in range(len(x))] for i in range(len(w))]
        db = [db[i] + dp[i] for i in range(len(dp))]

   
    dw = [[dw[i][j] / n for j in range(len(dw[i]))] for i in range(len(w))]
    db = [db[i] / n for i in range(len(db))]

    w = [[w[i][j] - (lr * dw[i][j]) for j in range(len(w[i]))] for i in range(len(w))]
    b = [b[i] - (lr * db[i]) for i in range(len(db))]

    if epoch % 1000 == 0 or epoch == 4999:
        print(f"epoch {epoch:4d} | loss {total_loss/n:.6f} | w={[[round(v, 3) for v in row] for row in w]}, b={[round(v, 3) for v in b]}")