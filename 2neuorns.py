w1 = 0.5
b1 = 0.1

w2 = 0.5
b2 = 0.1

lr = 0.0001

dataset = [
    (1.0, 5.0),
    (2.0, 8.0),
    (3.0, 11.0),
    (4.0, 14.0),
    (0.0, 2.0)
]


env={"w1":0,"b1":0, 'w2':0,'b2':0}
for epoch in range(10000):
    for x,y in dataset:
        h=w1*x+b1
        p=w2*h+b2
        
        error = p - y
        loss = error ** 2

            
        dw2 = 2 * error * h
        db2 = 2 * error

        dw1 = 2 * error * w2 * x
        db1 = 2 * error * w2
    
    
        w1-= lr*dw1
        w2-=lr*dw2
        
        b1 -= lr * db1
        b2-= lr*db2
        
        
        print(epoch, loss, w2, b2)
        env['w1']=w1
        env['b1']=b1
        env['b2']=b2
        env['w2']=w2



def predict(w,b,x,w1,b1):
    h = w*x+b
    return w1*h+b1
test_dataset = [
    (10.0, 32.0),
    (20.0, 62.0),
    (-5.0, -13.0),
    (100.0, 302.0)
]

for x, y in test_dataset:
    prediction = predict(env['w1'],env['b1'],x,env['w2'],env['b2'])

    print("Predicted:", prediction, "Expected:", y)