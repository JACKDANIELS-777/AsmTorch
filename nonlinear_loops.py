import random

hidden_size = 3

w = [random.uniform(-1, 1) for _ in range(hidden_size)]
b = [0.0 for _ in range(hidden_size)]

v = [random.uniform(-1, 1) for _ in range(hidden_size)]
c = 0.0

lr = 0.0001

dataset = [
    (-1.0, 1.0),
    (-0.5, 0.25),
    (0.0, 0.0),
    (0.5, 0.25),
    (1.0, 1.0)
]

env = {}

for epoch in range(10000):
    total_loss = 0

    for x, y in dataset:
        h = []
        z = []

        # Forward propagation
        for i in range(hidden_size):
            z.append(w[i] * x + b[i])
            h.append(max(0, z[i]))

        p = sum(v[i] * h[i] for i in range(hidden_size)) + c

        error = p - y
        loss = error ** 2
        total_loss += loss

        # Backpropagation
        d_relus = [1 if j > 0 else 0 for j in z]

        dv = [2 * error * h[i] for i in range(hidden_size)]

        dw = [
            2 * error * v[i] * x * d_relus[i]
            for i in range(hidden_size)
        ]

        db = [
            2 * error * v[i] * d_relus[i]
            for i in range(hidden_size)
        ]

        dc = 2 * error

        # Update parameters
        w = [w[i] - lr * dw[i] for i in range(hidden_size)]
        v = [v[i] - lr * dv[i] for i in range(hidden_size)]
        b = [b[i] - lr * db[i] for i in range(hidden_size)]

        c -= lr * dc

    if epoch % 100 == 0:
        print(epoch, total_loss / len(dataset))

# Save trained parameters
env['w'] = w
env['v'] = v
env['c'] = c
env['b'] = b


def predict(x, env):
    h = []
    z = []

    for i in range(len(env['w'])):
        z.append(env['w'][i] * x + env['b'][i])
        h.append(max(0, z[i]))

    p = sum(
        env['v'][i] * h[i] for i in range(len(h))
    ) + env['c']

    return p


test_dataset = [
    (-0.75, 0.5625),
    (-0.25, 0.0625),
    (0.25, 0.0625),
    (0.75, 0.5625)
]

print("\nParameters:", 3 * hidden_size + 1)

for x, y in test_dataset:
    prediction = predict(x, env)
    print("Predicted:", prediction, "Expected:", y)