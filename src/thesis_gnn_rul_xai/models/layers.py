"""One layer of the network: mix each sensor with its neighbours, then reweigh.

Read README.md in this folder. It explains everything this file does.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from ..graph.relations import NO_RELATION, RELATION_TYPES, SELF_RELATION

__all__ = ["GraphConvolution", "RelationalGraphConvolution"]


class GraphConvolution(nn.Module):
    """One graph convolution layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError(
                "in_features and out_features must both be at least 1, got "
                f"{in_features} and {out_features}."
            )

        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        # ASSUMPTION A-12: no bias term in these layers. The paper's Equations
        # 8 to 10 print none, while its dense layers do print one, so we follow
        # what is printed. Pass bias=True to measure what it would change.
        # Written up in docs/assumptions/A-12.md.
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Set the starting values of the weights, before any training.

        ASSUMPTION A-14: pick the starting weights at random from the range the
        Glorot rule gives, which is set by how many numbers enter and leave the
        layer. The paper never says what it starts from. PyTorch spells the
        same rule xavier_uniform_, after Xavier Glorot, who proposed it — the
        two names mean one method. Explained in README.md in this folder;
        written up in docs/assumptions/A-14.md.
        """
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            # The same bound PyTorch's own Linear layer uses.
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, features: Tensor, adjacency: Tensor) -> Tensor:
        """Run one batch through the layer."""
        if features.dim() != 3:
            raise ValueError(
                "features must be shaped (batch, nodes, in_features), got "
                f"{tuple(features.shape)}."
            )
        if adjacency.dim() != 2 or adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError(
                f"adjacency must be a square matrix, got {tuple(adjacency.shape)}."
            )
        if features.shape[1] != adjacency.shape[0]:
            raise ValueError(
                f"features have {features.shape[1]} node(s) but the adjacency "
                f"matrix describes {adjacency.shape[0]}."
            )
        if features.shape[2] != self.in_features:
            raise ValueError(
                f"this layer expects {self.in_features} feature(s) per node, "
                f"got {features.shape[2]}."
            )

        # A_hat @ H, then @ W, in the order the paper's Equation 8 prints it.
        # One graph serves the whole batch: the same 14x14 matrix is applied to
        # every example in it, so it needs no copy per example.
        mixed = adjacency @ features
        output = mixed @ self.weight
        if self.bias is not None:
            output = output + self.bias
        return output

    def extra_repr(self) -> str:  # pragma: no cover - display only
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


class RelationalGraphConvolution(nn.Module):
    """One graph convolution layer whose connections carry labels, with one weight matrix per label (R-GCN). Not in the paper."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        relations: np.ndarray | Tensor,
        *,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if in_features < 1 or out_features < 1:
            raise ValueError(
                "in_features and out_features must both be at least 1, got "
                f"{in_features} and {out_features}."
            )
        table = torch.as_tensor(np.asarray(relations), dtype=torch.int64).clone()
        if table.dim() != 2 or table.shape[0] != table.shape[1]:
            raise ValueError(f"relations must be a square table, got {tuple(table.shape)}.")
        if not torch.equal(table, table.T):
            raise ValueError("relations must be symmetric: a connection carries one label both ways.")
        if bool((torch.diagonal(table) != SELF_RELATION).any()):
            raise ValueError(
                f"every sensor's tie to itself must carry the self label, {SELF_RELATION}."
            )
        off_diagonal = table[~torch.eye(table.shape[0], dtype=torch.bool)]
        if bool(((off_diagonal != NO_RELATION) & ((off_diagonal <= SELF_RELATION)
                                                  | (off_diagonal >= RELATION_TYPES))).any()):
            raise ValueError(
                f"a connection's label must lie between 1 and {RELATION_TYPES - 1}, or be "
                f"{NO_RELATION} where two sensors are not joined."
            )

        self.in_features = in_features
        self.out_features = out_features
        self.n_relations = RELATION_TYPES
        # Fixed, never learned: kept with the weights, so a stored network keeps
        # the labels it was trained with.
        self.register_buffer("relations", table)
        # ASSUMPTION A-46: one weight matrix per kind of connection, a sensor's
        # tie to itself counted as one more kind, as in Eq. 2 of Schlichtkrull et
        # al. (2018). Six matrices where the plain layer has one, each the plain
        # layer's shape. Written up in docs/assumptions/A-46.md.
        self.weight = nn.Parameter(torch.empty(RELATION_TYPES, in_features, out_features))
        # ASSUMPTION A-12: no bias term, as in the plain layer. bias=True adds one
        # per layer, shared by every kind of connection, as the plain layer's is.
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Set the starting values of the weights, before any training: each label's matrix drawn on its own, as the plain layer's one is."""
        # ASSUMPTION A-14: the Glorot rule, applied to each of the six matrices
        # as if it were the plain layer's only one, so each starts on the scale
        # the plain layer's matrix starts on.
        for matrix in self.weight:
            nn.init.xavier_uniform_(matrix)
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, features: Tensor, adjacency: Tensor) -> Tensor:
        """Run one batch through the layer."""
        if features.dim() != 3:
            raise ValueError(
                "features must be shaped (batch, nodes, in_features), got "
                f"{tuple(features.shape)}."
            )
        if adjacency.shape != self.relations.shape:
            raise ValueError(
                f"adjacency must be {tuple(self.relations.shape)}, the shape of the label "
                f"table, got {tuple(adjacency.shape)}."
            )
        if features.shape[1] != adjacency.shape[0]:
            raise ValueError(
                f"features have {features.shape[1]} node(s) but the adjacency "
                f"matrix describes {adjacency.shape[0]}."
            )
        if features.shape[2] != self.in_features:
            raise ValueError(
                f"this layer expects {self.in_features} feature(s) per node, "
                f"got {features.shape[2]}."
            )
        if bool(((adjacency != 0) & (self.relations == NO_RELATION)).any()):
            raise ValueError(
                "the graph joins a sensor pair that has no label, so this layer has no "
                "weight matrix for it."
            )

        # ASSUMPTION A-46: Eq. 2 of Schlichtkrull et al. (2018), with each
        # connection weighed by the rescaled graph's number for it in place of
        # their 1/c. The graph is split by label into six tables that add up to
        # it; each mixes the sensors' numbers, and its own matrix reweighs them.
        kinds = torch.arange(self.n_relations, device=self.relations.device)
        split = adjacency.unsqueeze(0) * (self.relations.unsqueeze(0) == kinds[:, None, None])
        mixed = torch.einsum("rij,bjf->brif", split, features)
        output = torch.einsum("brif,rfo->bio", mixed, self.weight)
        if self.bias is not None:
            output = output + self.bias
        return output

    def extra_repr(self) -> str:  # pragma: no cover - display only
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"relations={self.n_relations}, bias={self.bias is not None}"
        )
