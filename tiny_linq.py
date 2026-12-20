import random

random.seed(42)

vocab = [
    "get", "users", "older", "younger",
    "count", "how", "many",
    "sort", "order", "by", "age", "name"
]

operations = ["Where", "Count", "OrderBy"]


def tokenize(text):
    words = text.lower().split()
    return [1.0 if i in words else 0.0 for i in vocab]


samples = [
    ("get users older", 0.0),
    ("get users younger", 0.0),
    ("users older", 0.0),
    ("users younger", 0.0),

    ("count users", 1.0),
    ("how many users", 1.0),
    ("count all users", 1.0),
    ("how many", 1.0),

    ("sort users by age", 2.0),
    ("order users by name", 2.0),
    ("sort by name", 2.0),
    ("order by age", 2.0)
]

dataset = [(tokenize(x), y) for x, y in samples]

layers = [len(vocab), 8, 1]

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

                if l == len(w) - 1:
                    current_h.append(value)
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

        d[-1][0] = 2 * error

        for l in range(len(w) - 2, -1, -1):

            for i in range(len(b[l])):

                d_relu = 1 if z[l][i] > 0 else 0

                d[l][i] = sum(
                    d[l + 1][k] * w[l + 1][k][i]
                    for k in range(len(b[l + 1]))
                ) * d_relu

        # Weight gradients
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

        # Bias gradients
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


# Store trained parameters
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


# Decode numerical prediction
def decode(prediction):
    index = max(0, min(len(operations) - 1, round(prediction)))
    return operations[index]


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


# Test dataset
test_samples = [
    ("get older users", 0.0),
    ("how many older users", 1.0),
    ("count", 1.0),
    ("sort users by name", 2.0),
    ("order users by age", 2.0),
    ("get younger users by age", 0.0),
    ("sort users", 2.0),
    ("how many users by age", 1.0)
]

correct = 0

for x, y in test_samples:

    prediction = predict(tokenize(x), env)

    result = decode(prediction)
    expected = operations[int(y)]

    if result == expected:
        correct += 1

    print("\nPrompt:", x)
    print("Raw:", prediction)
    print("Predicted:", result)
    print("Expected:", expected)
    print("Correct:", result == expected)

print("\nAccuracy:", correct / len(test_samples) * 100, "%")


# Interactive inference
while True:

    text = input("\nEnter LINQ request: ")

    if text.lower() == "exit":
        break

    prediction = predict(tokenize(text), env)

    print("Raw:", prediction)
    print("Operation:", decode(prediction))