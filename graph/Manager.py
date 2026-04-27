from GCNConfig import GCNConfig
from typing import Tuple
import torch
import numpy as np
import scipy.sparse as sp
from GraphMath import GraphMath


class HepPhManager:
    def __init__(self, config: GCNConfig):
        self.config = config
        self.n_nodes = 0

    def prepare(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Load and process the cit-HepPh dataset
        :return:
        """
        # Load raw edge list
        raw = np.genfromtxt(self.config.filepath, skip_header=4, dtype=np.int32)

        # Mapping unique IDs to indices 0...N-1
        nodes = np.unique(raw) # Find every unique paper ID in the dataset
        self.n_nodes = len(nodes)
        node_map = {node: i for i, node in enumerate(nodes)} # Lookup table
        edges = np.vectorize(node_map.get)(raw)

        # Build adjacency matrix
        adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges.shape[:, 0], edges.shape[:, 1])),
                            shape=(self.n_nodes, self.n_nodes))

        # Convert to undirected
        adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)

        # Normalize adjacency matrix
        adj_norm = GraphMath.normalize_adj(adj)

        # Set features
        features = GraphMath.to_sparse_tensor(sp.eye(self.n_nodes).tocoo())

        return adj_norm, features
