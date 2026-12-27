xs = [-1.0, 0.0, 1.0, 2.0, 3.0]
ys = [ 0.0, 0.0, 1.0, 3.0, 5.0]

#We start at none 0 so that relu doesnt get lcoked up
w, b = 0.5, 0.5
lr = 0.01

for epoch in range(5000):
    n= len(xs)
    total_loss=0
    dw=0
    db=0
    for x,y in zip(xs,ys):
        z = w*x+b
        p = z if z > 0 else 0.0
        error = p-y
        total_loss += error**2
        
        dp= 2*error
        dz = dp * (1.0 if z > 0 else 0.0)
        dw += dz*x
        db += dz
        
    dw/=n
    db/=n
    w-= lr*dw
    b-= lr*db
        
    if epoch % 200 == 0 or epoch == 999:
        print(f"epoch {epoch:4d} | loss {total_loss/n:.6f} | w={w:.3f}, b={b:.3f}")