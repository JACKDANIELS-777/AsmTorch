x = 2.0
w = 0.5
b = 0.1

prediction = x * w + b
#error
target = 4.0
error = prediction - target
loss = error * error


dw = 2 * error * x
db = 2 * error


lr = 0.01

w -= lr * dw
b -= lr * db