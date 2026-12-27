xs = [
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
    [2.0, 1.0],
    [3.0, 2.0],
]
ys = [3.0, -2.0, 0.0, 2.0, 1.0]


w = [0.0, 0.0]
b = 0.0

lr = 0.01

for epoch in range(5000):
    n= len(xs)
    total_loss=0
    db=0.0
    dw=[0.0,0.0]
    for x,y in zip(xs,ys):
        p = sum([w[i] * x[i] for i in range(len(x))])  +b
        error = p-y
        total_loss += error**2
        
        dp= 2*error
        dw  = [dw[i] + dp*x[i] for i in range(len(dw))]
        db += dp
        
    dw = [dw[i] /n for i in range(len(dw))]
    db/=n
    w= [w[i]-(lr*dw[i]) for i in range(len(w))]
    b-= lr*db
        
    if epoch % 200 == 0 or epoch == 999:
        print(f"epoch {epoch:4d} | loss {total_loss/n:.6f} | w={w[:]}, b={b:.3f}")