import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import json
import numpy as np
import torch
from torch import nn

def configure_training(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(8)

def nn_features(values, mean, scale):
    x = np.array(values, dtype=np.float32, copy=True)
    if np.isinf(x).any():
        raise ValueError("Infinite neural-network features")
    x -= np.asarray(mean, dtype=np.float32)
    x /= np.asarray(scale, dtype=np.float32)
    np.copyto(x, 0., where=np.isnan(x))
    np.clip(x, -5, 5, out=x)
    return x

class DenseNet(nn.Module):
    def __init__(self, n_features, hidden, dropout):
        super().__init__()
        layers = []
        previous = n_features
        for width in hidden:
            layers += [nn.Linear(previous, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)]
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.layers = nn.Sequential(*layers)
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return self.layers(x).squeeze(-1)

def tensor_predict(model, tensor):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(tensor[start:start+8192]) for start in range(0, len(tensor), 8192)]).cpu().numpy()

class NeuralArtifact:
    def __init__(self, features, mean, scale, config, offset, model=None, device=None):
        self.features = list(features)
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.config = dict(config)
        self.offset = float(offset)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if not (len(self.features) == len(self.mean) == len(self.scale)):
            raise ValueError("Neural feature shape mismatch")
        if not np.isfinite(np.r_[self.mean, self.scale, self.offset]).all() or np.any(self.scale <= 0):
            raise ValueError("Invalid neural preprocessing")
        self.model = (model or DenseNet(len(features), config["hidden"], config["dropout"])).to(self.device)
        self.model.eval()

    def predict(self, frame, **kwargs):
        result = np.empty(len(frame), dtype=np.float32)
        for start in range(0, len(frame), 25000):
            end = min(start+25000, len(frame))
            x = nn_features(frame.iloc[start:end][self.features], self.mean, self.scale)
            tensor = torch.from_numpy(x).to(self.device)
            result[start:end] = tensor_predict(self.model, tensor)+self.offset
        return result

    def save(self, path):
        state = {"state::"+name: tensor.detach().cpu().numpy() for name, tensor in self.model.state_dict().items()}
        np.savez_compressed(path, features=np.asarray(self.features), mean=self.mean, scale=self.scale,
            config=json.dumps(self.config), offset=self.offset, **state)

    @classmethod
    def load(cls, path, device=None):
        with np.load(path, allow_pickle=False) as data:
            features = data["features"].tolist()
            config = json.loads(data["config"].item())
            model = DenseNet(len(features), config["hidden"], config["dropout"])
            state = {name[len("state::"):]: torch.from_numpy(data[name].copy()) for name in data.files if name.startswith("state::")}
            if any(not torch.isfinite(tensor).all() for tensor in state.values()):
                raise ValueError("Nonfinite neural weights")
            model.load_state_dict(state, strict=True)
            return cls(features, data["mean"], data["scale"], config, data["offset"].item(), model, device)
