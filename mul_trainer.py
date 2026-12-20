x = [2.0, 3.0, 5.0]
w = [0.5, 0.5, 0.5]

b = 0.1
y = 10.0
lr = 0.01
lr = 1 / (2 * (1 + sum(xx**2 for xx in x)))
#
env={"w":0,"b":0}
for epoch in range(100):
    p=0
    for i,xx in enumerate(x):
       p += xx*w[i]
    p+=b 
    #prediction = w * x + b
    error = p - y
    loss = error ** 2

    for i,xx in enumerate(x):
        dw = 2*error*xx
        w[i] -= lr * dw
    db = 2 * error

    
    b -= lr * db

    print(epoch, loss, w, b)
    env['w']=w
    env['b']=b
   


print(sum([ww*xx for ww,xx in zip(w,x)])+env['b'])