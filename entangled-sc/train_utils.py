import torch
import yaml


@torch.no_grad()
def make_aligned_clusters(ot_sampler, x0s, x1s, N, replace=True, num_clusters=None):
    """Pair source and target anchors, then take N nearest cells around each."""
    count = len(x0s) if num_clusters is None else num_clusters
    source_indices = torch.randint(len(x0s), (count,), device=x0s.device)
    source_anchors = x0s[source_indices]

    if ot_sampler is None:
        target_indices = torch.randint(len(x1s), (count,), device=x1s.device)
    else:
        plan = torch.as_tensor(ot_sampler.get_map(source_anchors, x1s), device=x0s.device)
        target_indices = torch.multinomial(plan, 1, replacement=replace).squeeze(1)

    source_neighbors = torch.cdist(source_anchors, x0s).topk(N, largest=False).indices
    target_neighbors = torch.cdist(x1s[target_indices], x1s).topk(N, largest=False).indices
    return x0s[source_neighbors], x1s[target_neighbors], target_neighbors


def load_config(path):
    with open(path, "r") as file:
        config = yaml.safe_load(file)
    return config
