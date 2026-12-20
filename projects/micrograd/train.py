from nn import MLP
import math

if __name__ == "__main__":
    my_mlp = MLP(3, [4, 4, 1])

    #dataset
    xs = [
        [1.0, 2.0, 3.0],
        [1.0, -2.0, 3.0],
        [-1.0, 2.0, -3.0],
        [-2.0, -4.0, -6.0]
    ]

    #targets
    ys = [1.0, -1.0, -1.0, 1.0]

    preds = [my_mlp(x) for x in xs]

    # calculate mse
    
    loss = sum([(ypred - ygt)**2 for ygt, ypred in zip(ys, preds)]) / len(ys)

    loss.backward()

    print([i.grad for i in my_mlp.parameters()])

    