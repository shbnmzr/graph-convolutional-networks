import scipy.sparse as sp
import torch
import numpy as np


class GraphMath:
    @staticmethod
    def normalize_adj(adj: sp.coo_matrix) -> torch.Tensor:
        """
        Localized first-order approximation of spectral graph convolutions[cite: 11, 25].
        Formula: D^-1/2 * (A + I) * D^-1/2[cite: 33, 82].
        """

        # Step 1: Add self-loop
        adj_tilde = adj + adj.eye(adj.shape[0])

        # Step 2: Compute degree matrix D_tilde
        row_sum = np.array(adj_tilde.sum(axis=1))
        d_inv_sqrt = np.power(row_sum, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
        d_mat_inv_sqrt = sp.diags(d_inv_sqrt)

        # Step 3: Symmetric normalization
        norm_adj = d_mat_inv_sqrt.dot(adj_tilde).dot(d_mat_inv_sqrt).tocoo()

        return GraphMath.to_sparse_tensor(norm_adj)

    @staticmethod
    def to_sparse_tensor(sparse_mx: sp.coo_matrix) -> torch.Tensor:
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col))).astype(np.int64)
        values = torch.from_numpy(sparse_mx.data.astype(np.float32))

        return torch.sparse_coo_tensor(indices=indices, values=values, size=torch.Size(sparse_mx.shape))
