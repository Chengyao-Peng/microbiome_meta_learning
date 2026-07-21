import torch
import torch.nn as nn
import torch.nn.functional as F

def get_prototypes(embeddings, labels, n_classes):
    """
    Compute prototypes as mean embeddings per class.
    Assumes embeddings shape: (batch_size, n_samples, dim)
    labels shape: (batch_size, n_samples)
    """
    prototypes = []
    for c in range(n_classes):
        mask = (labels == c)
        proto = embeddings[mask].mean(dim=0)
        prototypes.append(proto)
    return torch.stack(prototypes)

class MLPProto(nn.Module):
    def __init__(self, in_features=177, hidden_dim=1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(self, x):
        return self.net(x)

class ProtoNetPredictor:
    def __init__(self, model, prototypes, device):
        self.model = model
        self.prototypes = prototypes
        self.device = device
    
    @torch.no_grad()
    def predict(self, X):
        if not torch.is_tensor(X):
            X = torch.tensor(X, dtype=torch.float32)
        emb = self.model(X.to(self.device))
        return torch.cdist(emb, self.prototypes).argmin(dim=1).cpu().numpy()
    
    @torch.no_grad()
    def predict_proba(self, X):
        if not torch.is_tensor(X):
            X = torch.tensor(X, dtype=torch.float32)
        emb = self.model(X.to(self.device))
        dist = torch.cdist(emb, self.prototypes)
        return F.softmax(-dist, dim=1).cpu().numpy()

def load_meta_model(checkpoint_path, in_features):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Removed print(checkpoint_path) to avoid redundancy
    model = MLPProto(in_features=in_features).to(device)
    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("model.") or k.startswith("net.") or k.startswith("encoder."):
            k = k.split(".", 1)[1]
        cleaned[k] = v
    final_state_dict = {"net." + k if not k.startswith("net.") else k: v
                        for k, v in cleaned.items()}
    model.load_state_dict(final_state_dict)
    model.eval()
    return model, device

def adapt_meta_model(support_X, support_y, model, device):
    if not torch.is_tensor(support_X):
        support_X = torch.tensor(support_X, dtype=torch.float32)
    if not torch.is_tensor(support_y):
        support_y = torch.tensor(support_y, dtype=torch.long)
    with torch.no_grad():
        support_emb = model(support_X.to(device))
    n_classes = int(support_y.max() + 1)
    prototypes = get_prototypes(
        support_emb.unsqueeze(0),
        support_y.unsqueeze(0),
        n_classes
    ).squeeze(0)
    return ProtoNetPredictor(model, prototypes, device)
