import torch
import torch.nn.functional as F
from torch import nn
from torch_rechub.basic.layers import MLP
from typing import Dict, Iterable, List, Optional
import numpy as np


class YoutubeDNN(torch.nn.Module):
    def __init__(
        self,
        user_features: Iterable,
        item_features: Iterable,
        user_params: dict,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.user_features = list(user_features)
        self.item_features = list(item_features)
        self.temperature = temperature
        self.mode: Optional[str] = None

        self.embedding_tables = nn.ModuleDict()
        for fea in self.user_features + self.item_features:
            vocab_size = getattr(fea, "vocab_size", None)
            emb_dim = getattr(fea, "emb_dim", None)
            if vocab_size and emb_dim:
                self.embedding_tables[fea.name] = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        self.user_dims = sum((getattr(fea, "emb_dim", 0) or 0) for fea in self.user_features)
        self.item_dims = sum((getattr(fea, "emb_dim", 0) or 0) for fea in self.item_features)
        dims = user_params.get("dims", [])
        self.user_out_dim = user_params.get("output_dim") or (dims[-1] if dims else self.user_dims)
        self.user_mlp = MLP(self.user_dims, output_layer=False, **user_params)
        self.item_projector = nn.Linear(self.item_dims, self.user_out_dim)

    def set_mode(self, mode: Optional[str]):
        self.mode = mode

    def _update_mode(self, mode: str):
        self.mode = mode

    def _pool_sequence(self, emb: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if lengths is None:
            lengths = torch.full((emb.size(0),), emb.size(1), dtype=torch.long, device=emb.device)
        else:
            lengths = lengths.to(emb.device)
        seq_len = emb.size(1)
        arange = torch.arange(seq_len, device=emb.device)
        mask = (arange.unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(-1).type_as(emb)
        masked = emb * mask
        lengths = lengths.clamp(min=1).unsqueeze(1)
        return masked.sum(dim=1) / lengths

    def _embed_feature(self, x: Dict[str, torch.Tensor], feature) -> torch.Tensor:
        tensor = x[feature.name].long()
        emb = self.embedding_tables[feature.name](tensor)
        if feature.type in ("varlen_sparse", "sequence"):
            length_key = f"{feature.name}_len"
            lengths = x.get(length_key) or x.get("hist_len")
            if lengths is not None:
                lengths = lengths.long()
            return self._pool_sequence(emb, lengths)
        return emb

    def _encode_features(self, x: Dict[str, torch.Tensor], features) -> torch.Tensor:
        embs = [self._embed_feature(x, fea) for fea in features]
        return torch.cat(embs, dim=1)

    def forward(self, x: Dict[str, torch.Tensor]):
        user_embedding = self.user_tower(x)
        item_embedding = self.item_tower(x)
        if self.mode == "user":
            return user_embedding
        if self.mode == "item":
            return item_embedding
        y = (user_embedding * item_embedding).sum(dim=2)
        return y / self.temperature

    def user_tower(self, x: Dict[str, torch.Tensor]):
        if self.mode == "item":
            return None
        input_user = self._encode_features(x, self.user_features)
        user_embedding = self.user_mlp(input_user).unsqueeze(1)
        user_embedding = F.normalize(user_embedding, p=2, dim=2)
        if self.mode == "user":
            return user_embedding.squeeze(1)
        return user_embedding

    def item_tower(self, x: Dict[str, torch.Tensor]):
        if self.mode == "user":
            return None
        input_item = self._encode_features(x, self.item_features)
        projected = self.item_projector(input_item)
        item_embedding = projected.unsqueeze(1)
        item_embedding = F.normalize(item_embedding, p=2, dim=2)
        if self.mode == "item":
            return item_embedding.squeeze(1)
        return item_embedding


class TorchPredictor(torch.nn.Module):
    def __init__(self, base_model: YoutubeDNN, mode: str):
        super().__init__()
        self.base_model = base_model
        self.mode = mode

    def forward(self, x: Dict[str, torch.Tensor]):
        self.base_model.set_mode(self.mode)
        return self.base_model(x)

    def _to_tensor_dict(self, inputs: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        tensor_dict = {}
        for key, value in inputs.items():
            array = np.asarray(value)
            dtype = torch.long if np.issubdtype(array.dtype, np.integer) else torch.float32
            tensor_dict[key] = torch.as_tensor(array, dtype=dtype)
        return tensor_dict

    def predict(self, inputs: Dict[str, np.ndarray], batch_size: int = 4096):
        # 自动检测模型所在的设备，而不是硬编码为CPU
        device = next(self.parameters()).device
        tensors = self._to_tensor_dict(inputs)
        samples = len(next(iter(tensors.values())))
        self.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, samples, batch_size):
                end = start + batch_size
                batch = {k: tensor[start:end].to(device) for k, tensor in tensors.items()}
                out = self(batch)
                outputs.append(out.cpu().numpy())
        return np.concatenate(outputs, axis=0)


def _feature_matches_keywords(feature, keywords: List[str]) -> bool:
    groups = getattr(feature, "group", None) or []
    if isinstance(groups, str):
        groups = [groups]
    text = " ".join(groups + [str(getattr(feature, "name", "")).lower()]).lower()
    return any(keyword in text for keyword in keywords)


def build_youtubednn_model(feature_columns: List, model_params: dict):
    user_keywords = ["user", "hist"]
    item_keywords = ["item", "target"]
    user_features = [fc for fc in feature_columns if _feature_matches_keywords(fc, user_keywords)]
    item_features = [fc for fc in feature_columns if _feature_matches_keywords(fc, item_keywords)]
    if not user_features or not item_features:
        raise ValueError("Need both user and item features to build YoutubeDNN")

    user_params = {
        "dims": model_params.get("dnn_units", []),
        "dropout": model_params.get("dropout", 0),
        "activation": model_params.get("activation", "relu"),
    }
    temperature = float(model_params.get("temperature", 1.0))
    model = YoutubeDNN(user_features, item_features, user_params, temperature=temperature)
    user_model = TorchPredictor(model, "user")
    item_model = TorchPredictor(model, "item")
    return model, user_model, item_model