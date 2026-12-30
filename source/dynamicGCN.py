import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicGCN(nn.Module):

    def __init__(
        self,
        input_dim=512,
        hidden_dim=256,
        output_dim=512,
        similarity_threshold=0.0,
        sigma=1.0
    ):
        super().__init__()

        if sigma <= 0:
            raise ValueError("sigma must be positive")

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.sigma = sigma
        self.similarity_threshold = similarity_threshold

        # Learnable graph convolution layers
        self.conv1 = nn.Linear(
            input_dim,
            hidden_dim,
            bias=False
        )

        self.conv2 = nn.Linear(
            hidden_dim,
            output_dim,
            bias=False
        )

        # Graph storage
        self.register_buffer(
            "nodes",
            torch.empty(0, input_dim)
        )

        self.register_buffer(
            "adjacency",
            torch.empty(0, 0)
        )

    # --------------------------------------------------
    # NODE INSERTION
    # --------------------------------------------------

    def insert_nodes(self, new_nodes):
        """
        Insert one or multiple nodes.

        Accepted shapes:
            [512]       -> one node
            [1, 512]    -> one node
            [N, 512]    -> N nodes
        """

        if new_nodes.dim() == 1:
            new_nodes = new_nodes.unsqueeze(0)

        if new_nodes.dim() != 2:
            raise ValueError(
                "Nodes must have shape [N, input_dim]"
            )

        if new_nodes.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} features, "
                f"got {new_nodes.shape[1]}"
            )

        new_nodes = new_nodes.to(
            device=self.nodes.device,
            dtype=self.nodes.dtype
        )

        # Store node features
        self.nodes = torch.cat(
            [self.nodes, new_nodes.detach()],
            dim=0
        )

    # --------------------------------------------------
    # ADJACENCY CONSTRUCTION
    # --------------------------------------------------

    def build_adjacency(self):
        """
        Construct adjacency using normalized Gaussian similarity.
        """

        if self.num_nodes() == 0:
            self.adjacency = self.nodes.new_empty((0, 0))
            return self.adjacency

        # Normalize node features
        X = F.normalize(
            self.nodes,
            p=2,
            dim=1
        )

        # Squared Euclidean distances
        distances = torch.cdist(
            X,
            X,
            p=2
        ).pow(2)

        # Gaussian similarity
        A = torch.exp(
            -distances / (2 * self.sigma ** 2)
        )

        # Remove self-connections temporarily
        A.fill_diagonal_(0)

        # Optional similarity threshold
        if self.similarity_threshold > 0:
            A = torch.where(
                A >= self.similarity_threshold,
                A,
                torch.zeros_like(A)
            )

        # Add self-loops
        A = A + torch.eye(
            self.num_nodes(),
            device=A.device,
            dtype=A.dtype
        )

        self.adjacency = A

        return self.adjacency

    # --------------------------------------------------
    # ADJACENCY NORMALIZATION
    # --------------------------------------------------

    def normalize_adjacency(self):
        """
        Symmetric adjacency normalization:
        D^(-1/2) A D^(-1/2)
        """

        A = self.adjacency

        if A.numel() == 0:
            return A

        degree = A.sum(dim=1)

        degree_inv_sqrt = degree.clamp(
            min=1e-8
        ).pow(-0.5)

        A_norm = (
            degree_inv_sqrt.unsqueeze(1)
            * A
            * degree_inv_sqrt.unsqueeze(0)
        )

        return A_norm

    # --------------------------------------------------
    # GRAPH CONVOLUTION / MESSAGE PASSING
    # --------------------------------------------------

    def forward(self):
        """
        Perform two-layer graph convolution.

        Returns:
            Updated node embeddings [N, output_dim]
        """

        if self.num_nodes() == 0:
            return self.nodes.new_empty(
                (0, self.output_dim)
            )

        if self.adjacency.shape[0] != self.num_nodes():
            raise RuntimeError(
                "Adjacency matrix is outdated. "
                "Call build_adjacency() after inserting nodes."
            )

        A_norm = self.normalize_adjacency()

        # First graph convolution
        x = self.conv1(self.nodes)

        # Message passing
        x = A_norm @ x

        x = F.relu(x)

        # Second graph convolution
        x = self.conv2(x)

        x = A_norm @ x

        return x

    # --------------------------------------------------
    # GRAPH MANAGEMENT
    # --------------------------------------------------

    def reset(self):
        """
        Remove all graph nodes without resetting
        learnable GCN parameters.
        """

        self.nodes = self.nodes.new_empty(
            (0, self.input_dim)
        )

        self.adjacency = self.adjacency.new_empty(
            (0, 0)
        )

    def num_nodes(self):
        return self.nodes.shape[0]
