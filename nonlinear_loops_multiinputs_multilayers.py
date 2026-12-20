import random

layers = [2, 8, 4, 1]

lr = 0.001
epochs = 5000

# Initialize parameters
w = []
b = []

for l in range(len(layers) - 1):

    w.append([
        [random.uniform(-1, 1) for _ in range(layers[l])]
        for _ in range(layers[l + 1])
    ])

    b.append([
        0.0 for _ in range(layers[l + 1])
    ])


dataset = [
    ([float(a), float(b)], float(abs(a) + abs(b)))
    for a in range(-3, 4)
    for b in range(-3, 4)
]

env = {}

# Training
for epoch in range(epochs):

    total_loss = 0

    for x, y in dataset:

        # Forward propagation
        h = [x]
        z = []

        for l in range(len(w)):

            current_z = []
            current_h = []

            for i in range(len(w[l])):

                value = sum(
                    w[l][i][j] * h[l][j]
                    for j in range(len(h[l]))
                ) + b[l][i]

                current_z.append(value)

                # Linear output layer
                if l == len(w) - 1:
                    current_h.append(value)

                # ReLU hidden layers
                else:
                    current_h.append(max(0, value))

            z.append(current_z)
            h.append(current_h)

        p = h[-1][0]

        error = p - y
        loss = error ** 2

        total_loss += loss

        # Backpropagation
        d = [
            [0.0 for _ in layer]
            for layer in b
        ]

        # Output error signal
        d[-1][0] = 2 * error

        # Propagate backwards through hidden layers
        for l in range(len(w) - 2, -1, -1):

            for i in range(len(b[l])):

                d_relu = 1 if z[l][i] > 0 else 0

                d[l][i] = sum(
                    d[l + 1][k] * w[l + 1][k][i]
                    for k in range(len(b[l + 1]))
                ) * d_relu

        # Calculate weight gradients
        dw = [
            [
                [
                    d[l][i] * h[l][j]
                    for j in range(len(w[l][i]))
                ]
                for i in range(len(w[l]))
            ]
            for l in range(len(w))
        ]

        # Calculate bias gradients
        db = [
            [d[l][i] for i in range(len(b[l]))]
            for l in range(len(b))
        ]

        # Update parameters
        for l in range(len(w)):

            for i in range(len(w[l])):

                for j in range(len(w[l][i])):

                    w[l][i][j] -= lr * dw[l][i][j]

                b[l][i] -= lr * db[l][i]

    if epoch % 100 == 0:
        print(epoch, total_loss / len(dataset))


# Save trained parameters
env["w"] = w
env["b"] = b
env["layers"] = layers


# Inference
def predict(x, env):

    h = x

    for l in range(len(env["w"])):

        current_h = []

        for i in range(len(env["w"][l])):

            value = sum(
                env["w"][l][i][j] * h[j]
                for j in range(len(h))
            ) + env["b"][l][i]

            if l == len(env["w"]) - 1:
                current_h.append(value)
            else:
                current_h.append(max(0, value))

        h = current_h

    return h[0]


test_dataset = [
    ([1.5, -2.5], 4.0),
    ([-0.5, -1.5], 2.0),
    ([2.5, 0.5], 3.0),
    ([-4.0, 5.0], 9.0)
]


# Count parameters
weight_count = sum(
    len(neuron)
    for layer in w
    for neuron in layer
)

bias_count = sum(len(layer) for layer in b)

print("\nArchitecture:", layers)
print("Weights:", weight_count)
print("Biases:", bias_count)
print("Parameters:", weight_count + bias_count)

for x, y in test_dataset:

    prediction = predict(x, env)

    print("Predicted:", prediction, "Expected:", y)