w = 0.5
b = 0.1
lr = 0.1

x = 2.0
y = 4.0
#
env={"w":0,"b":0}
for epoch in range(100):
    prediction = w * x + b
    error = prediction - y
    loss = error ** 2

    dw = 2 * error * x
    db = 2 * error

    w -= lr * dw
    b -= lr * db

    print(epoch, loss, w, b)
    env['w']=w
    env['b']=b
   

print(env['w']*x+env['b'])