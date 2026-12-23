def forward(w,x,b):
    return w*x+b
    
    
def update(w,x,b,y):
    p = forward(w,x,b)
    error = p-y
    loss = error**2
    return error



def main():
    y=7
    w=0
    b=0
    lr=0.001
    train = [(1, 3), (3, 7), (5, 11)]
    for i in range(1000):
        for x,y in train:
            error = update(w,x,b,y)
            w -= lr*(2*error)*x
            b -= lr * (2*error)
            print(b)
    print(forward(w,3,b))
    
    
main()