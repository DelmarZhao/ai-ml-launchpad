from nn import MLP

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

    # training loop
    lr = 0.2
    for step in range(200):
        # forward pass
        preds = [my_mlp(x) for x in xs]
        loss = sum((ypred - ygt) ** 2 for ygt, ypred in zip(ys, preds)) / len(ys)

        # zero gradients before backward pass
        for p in my_mlp.parameters():
            p.grad = 0.0

        # backward pass
        loss.backward()

        # gradient descent update
        for p in my_mlp.parameters():
            p.data += lr * -p.grad

        if step % 20 == 0 or step == 199:
            print(f"step {step:3d} | loss {loss.data:.6f}")

    print("preds  :", [round(p.data, 4) for p in preds])
    print("targets:", ys)

    