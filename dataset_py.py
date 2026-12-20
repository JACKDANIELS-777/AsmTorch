dataset = [
    ([1, 2], 13),
    ([2, 1], 12),
    ([3, 4], 23),
    ([4, 3], 22),
    ([0, 0], 5)
]

w = [0.5, 0.5]
b = 0.1
lr = 0.01

env={"w":0,"b":0}
for epoch in range(1000):
    for x,y in dataset:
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

def predict(x):
    return sum([ww*xx for ww,xx in zip(w,x)])+env['b']


test_dataset = [
    ([100, 200], 805),
    ([10, 10], 55),
    ([5, 7], 36),
    ([-2, 3], 10)
]

for x, y in test_dataset:
    prediction = sum(ww * xx for ww, xx in zip(w, x)) + b

    print("Predicted:", prediction, "Expected:", y)