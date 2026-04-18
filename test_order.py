import networkx as nx
from base_network import _sample_nodes
G = nx.Graph()
G.add_nodes_from([1, 2, 3, 4, 5])
G.add_edges_from([(1,2), (2,3), (3,4), (4,5)])
cc = max(nx.connected_components(G), key=len)
largest_cc = G.subgraph(cc)
print(list(G.nodes))
print(list(largest_cc.nodes))
