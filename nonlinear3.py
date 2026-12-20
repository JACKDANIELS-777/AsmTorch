# Hidden layer
w1 = 0.5
b1 = 0.1

w2 = -0.3
b2 = 0.2

w3 = 0.7
b3 = -0.1

# Output layer
w4 = 0.4
w5 = -0.2
w6 = 0.6
b4 = 0.1

lr = 0.0001

dataset = [
    (-3.0, 0.0),
    (-2.0, 0.0),
    (-1.0, 0.0),
    (0.0, 0.0),
    (1.0, 2.0),
    (2.0, 4.0),
    (3.0, 6.0)
]

env = {}

for epoch in range(5000):
    total_loss = 0

    for x, y in dataset:

        # Forward propagation
        z1 = w1 * x + b1
        z2 = w2 * x + b2
        z3 = w3 * x + b3

        h1 = max(0, z1)
        h2 = max(0, z2)
        h3 = max(0, z3)

        p = w4 * h1 + w5 * h2 + w6 * h3 + b4

        error = p - y
        loss = error ** 2
        total_loss += loss

        # Activation derivatives
        d_relu1 = 1 if z1 > 0 else 0
        d_relu2 = 1 if z2 > 0 else 0
        d_relu3 = 1 if z3 > 0 else 0

        # Output neuron gradients
        dw4 = 2 * error * h1
        dw5 = 2 * error * h2
        dw6 = 2 * error * h3
        db4 = 2 * error

        # Hidden neuron 1
        dw1 = 2 * error * w4 * x * d_relu1
        db1 = 2 * error * w4 * d_relu1

        # Hidden neuron 2
        dw2 = 2 * error * w5 * x * d_relu2
        db2 = 2 * error * w5 * d_relu2

        # Hidden neuron 3
        dw3 = 2 * error * w6 * x * d_relu3
        db3 = 2 * error * w6 * d_relu3

        # Update all weights
        w1 -= lr * dw1
        w2 -= lr * dw2
        w3 -= lr * dw3
        w4 -= lr * dw4
        w5 -= lr * dw5
        w6 -= lr * dw6

        # Update all biases
        b1 -= lr * db1
        b2 -= lr * db2
        b3 -= lr * db3
        b4 -= lr * db4

    print(epoch, total_loss / len(dataset))

# Save all 10 trained parameters
env["w1"] = w1
env["w2"] = w2
env["w3"] = w3
env["w4"] = w4
env["w5"] = w5
env["w6"] = w6

env["b1"] = b1
env["b2"] = b2
env["b3"] = b3
env["b4"] = b4


def predict(x, env):
    h1 = max(0, env["w1"] * x + env["b1"])
    h2 = max(0, env["w2"] * x + env["b2"])
    h3 = max(0, env["w3"] * x + env["b3"])

    return (
        env["w4"] * h1 +
        env["w5"] * h2 +
        env["w6"] * h3 +
        env["b4"]
    )


test_dataset = [
    (-10.0, 0.0),
    (-0.5, 0.0),
    (0.5, 1.0),
    (1.5, 3.0),
    (5.0, 10.0),
    (10.0, 20.0)
]

for x, y in test_dataset:
    prediction = predict(x, env)
    print("Predicted:", prediction, "Expected:", y)