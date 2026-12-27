xs = [1.0, 2.0, 3.0, 4.0]
ys = [3.0, 5.0, 7.0, 9.0]

w, b = 0.0, 0.0
lr = 0.01

for epoch in range(1000):
    n= len(xs)
    total_loss=0
    dw=0
    db=0
    for x,y in zip(xs,ys):
        p = w*x + b
        error = p-y
        total_loss += error**2
        
        dp= 2*error
        dw += dp*x
        db += dp
        
    dw/=n
    db/=n
    w-= lr*dw
    b-= lr*db
        
    if epoch % 200 == 0 or epoch == 999:
        print(f"epoch {epoch:4d} | loss {total_loss/n:.6f} | w={w:.3f}, b={b:.3f}")