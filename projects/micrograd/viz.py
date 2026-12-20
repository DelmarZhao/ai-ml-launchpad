"""Graphviz visualization helper for inspecting micrograd Value graphs."""

from graphviz import Digraph


def trace(root):
    nodes, edges = set(), set()

    def build(v):
        if v not in nodes:
            nodes.add(v)
            children = getattr(v, "_prev", getattr(v, "children", ()))
            for child in children:
                edges.add((child, v))
                build(child)

    build(root)
    return nodes, edges


def draw_dot(root, format="png", rankdir="LR"):
    """Build a Graphviz Digraph showing each Value's label, data, and grad."""
    dot = Digraph(format=format, graph_attr={"rankdir": rankdir})
    nodes, edges = trace(root)

    for n in nodes:
        uid = str(id(n))
        label = getattr(n, "label", "")
        grad = getattr(n, "grad", 0.0)
        dot.node(
            name=uid,
            label=f"{{ {label} | data {n.data:.4f} | grad {grad:.4f} }}",
            shape="record",
        )
        op = getattr(n, "_op", "")
        if op:
            dot.node(name=uid + op, label=op)
            dot.edge(uid + op, uid)

    for n1, n2 in edges:
        dot.edge(str(id(n1)), str(id(n2)) + getattr(n2, "_op", ""))

    return dot


def save_graph(root, output_path="projects/micrograd/graph", format="png"):
    """Render the graph to disk (e.g., projects/micrograd/graph.png) for viewing in VS Code."""
    dot = draw_dot(root, format=format)
    return dot.render(output_path, cleanup=True)
