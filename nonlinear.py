w1 = 0.5
b1 = 0.1

w2 = 0.5
b2 = 0.1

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


env={"w1":0,"b1":0, 'w2':0,'b2':0}
for epoch in range(5000):
    for x,y in dataset:
        z=w1*x+b1
        h=max(0,z)
        
        p=w2*h+b2
        
        error = p - y
        loss = error ** 2
        
        d_relu = 1 if z > 0 else 0
            
        dw2 = 2 * error * h
        db2 = 2 * error

        dw1 = 2 * error * w2 * x * d_relu
        db1 = 2 * error * w2 * d_relu
    
    
        w1-= lr*dw1
        w2-=lr*dw2
        
        b1 -= lr * db1
        b2-= lr*db2
        
        
        print(epoch, loss, w2, b2)
        env['w1']=w1
        env['b1']=b1
        env['b2']=b2
        env['w2']=w2



def predict(w, b, x, w1, b1):
    z = w * x + b
    h = max(0, z)
    return w1 * h + b1
    
test_dataset = [
    (-10.0, 0.0),
    (-0.5, 0.0),
    (0.5, 1.0),
    (1.5, 3.0),
    (5.0, 10.0),
    (10.0, 20.0)
]

for x, y in test_dataset:
    prediction = predict(env['w1'],env['b1'],x,env['w2'],env['b2'])

    print("Predicted:", prediction, "Expected:", y)