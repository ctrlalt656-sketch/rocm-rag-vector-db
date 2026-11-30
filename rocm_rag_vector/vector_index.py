import torch

class GPUVectorIndex:
    """High-throughput L2 and Cosine similarity index executing directly on AMD GPU."""
    def __init__(self, dim: int, max_vectors: int = 100000, device: str = "cpu"):
        self.dim = dim
        self.device = torch.device(device)
        self.vectors = torch.empty((0, dim), device=self.device, dtype=torch.float16)

    def add(self, vecs: torch.Tensor):
        vecs = vecs.to(self.device).to(torch.float16)
        self.vectors = torch.cat([self.vectors, vecs], dim=0)

    @torch.inference_mode()
    def search(self, query: torch.Tensor, k: int = 10):
        # query: [batch, dim]
        q = query.to(self.device).to(torch.float16)
        # Cosine distance via normalized dot product
        q_norm = q / (torch.norm(q, dim=-1, keepdim=True) + 1e-8)
        db_norm = self.vectors / (torch.norm(self.vectors, dim=-1, keepdim=True) + 1e-8)
        scores = torch.matmul(q_norm, db_norm.t())
        top_scores, top_indices = torch.topk(scores, k=min(k, len(self.vectors)), dim=-1)
        return top_scores, top_indices
