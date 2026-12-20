from engine import Value
from viz import save_graph

if __name__ == "__main__":
    a = Value(1, label='a')
    b = Value(2, label='b')
    c = a + b; c.label='c'
    d = Value(10, label = 'd')
    L = c * d; L.label = 'L'

    L.backward()

    save_graph(L)
    print(L)

    e = a + 1
    f = 1 + b
    print(e)
    print(f)