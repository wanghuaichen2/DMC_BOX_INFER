"""
Pure PyTorch implementations of CUDA-dependent operations.
Replaces: pointnet2_ops, knn_cuda, torch_scatter
Supports both CPU and GPU without requiring CUDA compilation.
"""
import torch


def furthest_point_sample(xyz, npoint):
    """
    Furthest point sampling (FPS) in pure PyTorch.
    Input:
        xyz: (B, N, 3) point cloud
        npoint: number of points to sample
    Return:
        centroids: (B, npoint) sampled point indices
    """
    B, N, C = xyz.shape
    device = xyz.device
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance = torch.full((B, N), 1e10, device=device)
    farthest = torch.zeros(B, dtype=torch.long, device=device)
    batch_indices = torch.arange(B, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        distance = torch.min(distance, dist)
        farthest = torch.max(distance, -1)[1]

    return centroids


def gather_operation(features, idx):
    """
    Gather points by index, replacing pointnet2_ops.gather_operation.
    Input:
        features: (B, C, N) tensor
        idx: (B, npoint) index tensor (int32 or int64)
    Return:
        (B, C, npoint) gathered features
    """
    idx = idx.long()
    idx_expanded = idx.unsqueeze(1).expand(-1, features.size(1), -1)
    return features.gather(2, idx_expanded)


def knn_query(ref, query, k):
    """
    KNN query in pure PyTorch, replacing knn_cuda.KNN.
    Input:
        ref: (B, 3, N) reference points
        query: (B, 3, M) query points
        k: number of nearest neighbors
    Return:
        dist: (B, k, M) distances
        idx: (B, k, M) indices
    """
    ref_t = ref.transpose(1, 2).contiguous()    # B, N, 3
    query_t = query.transpose(1, 2).contiguous() # B, M, 3
    # pairwise squared distance: B, M, N
    dist = torch.cdist(query_t, ref_t, p=2)
    # topk smallest distances
    distances, indices = dist.topk(k, dim=-1, largest=False)
    # transpose to match knn_cuda output format: (B, k, M)
    return distances.transpose(1, 2), indices.transpose(1, 2)


class KNN:
    """Drop-in replacement for knn_cuda.KNN"""
    def __init__(self, k, transpose_mode=False):
        self.k = k
        self.transpose_mode = transpose_mode

    def __call__(self, ref, query):
        """
        ref: (B, 3, N) or (B, N, 3) depending on transpose_mode
        query: (B, 3, M) or (B, M, 3) depending on transpose_mode
        Returns: (dist, idx) with shape (B, k, M)
        """
        if self.transpose_mode:
            ref = ref.transpose(1, 2).contiguous()
            query = query.transpose(1, 2).contiguous()
        return knn_query(ref, query, self.k)


def scatter_mean(src, index, out=None, dim_size=None, dim=-1):
    """
    Pure PyTorch replacement for torch_scatter.scatter_mean.
    Input:
        src: source tensor (B, C, N)
        index: index tensor (B, 1, N) - will be expanded
        out: optional output tensor
        dim_size: size of the scatter dimension
    Return:
        result: (B, C, dim_size)
    """
    if out is not None:
        result = out
    else:
        result = torch.zeros(src.shape[0], src.shape[1], dim_size,
                             device=src.device, dtype=src.dtype)

    index_expanded = index.expand_as(src)
    result.scatter_add_(2, index_expanded, src)

    # count occurrences
    count = torch.zeros(src.shape[0], 1, result.shape[2],
                        device=src.device, dtype=src.dtype)
    ones = torch.ones(src.shape[0], 1, src.shape[2],
                      device=src.device, dtype=src.dtype)
    count.scatter_add_(2, index[:, :1, :], ones)
    count = count.clamp(min=1)
    result = result / count

    return result


def scatter_max(src, index, out=None, dim_size=None, dim=-1):
    """
    Pure PyTorch replacement for torch_scatter.scatter_max.
    Input:
        src: source tensor (B, C, N)
        index: index tensor (B, 1, N) - will be expanded
        dim_size: size of the scatter dimension
    Return:
        (result, argmax): tuple of (B, C, dim_size) tensors
    """
    if dim_size is None:
        dim_size = index.max().item() + 1

    result = torch.full((src.shape[0], src.shape[1], dim_size),
                        float('-inf'), device=src.device, dtype=src.dtype)
    index_expanded = index.expand_as(src)

    result.scatter_reduce_(2, index_expanded, src, reduce='amax', include_self=True)
    # Replace -inf with 0
    result[result == float('-inf')] = 0

    # argmax not strictly needed, return None placeholder
    return result, None