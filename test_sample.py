import networkx as nx
from base_network import _sample_nodes
import random

def test(n, added=0):
    nodes = list(range(n))
    nodes.extend(range(n, n+added))
    return _sample_nodes(nodes, 120)

orig = test(1000)
new = test(1000, 1)

print("Same?", orig == new)
print("Overlap:", len(set(orig).intersection(set(new))))
