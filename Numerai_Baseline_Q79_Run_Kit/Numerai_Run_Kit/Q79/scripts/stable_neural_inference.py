"""Fixed-shape, contiguous inference for the existing row-wise dense networks."""
import numpy as np
from neural_core import NeuralArtifact, nn_features, torch

FIXED_ROWS = 8192


class FixedShapeNeural:
    def __init__(self, artifact):
        self.artifact = artifact
        self.features = artifact.features
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")

    @classmethod
    def load(cls, path, device=None):
        return cls(NeuralArtifact.load(path, device=device))

    def predict(self, frame, **kwargs):
        result = np.empty(len(frame), dtype=np.float32)
        if not len(frame):
            return result
        artifact = self.artifact
        artifact.model.eval()
        # Identical GEMM shape/strides even for the final partial batch.
        buffer = torch.zeros((FIXED_ROWS, len(self.features)), dtype=torch.float32, device=artifact.device)
        with torch.inference_mode():
            for start in range(0, len(frame), FIXED_ROWS):
                end = min(start+FIXED_ROWS, len(frame))
                values = nn_features(frame.iloc[start:end][self.features], artifact.mean, artifact.scale)
                buffer.zero_()
                buffer[:end-start].copy_(torch.from_numpy(values))
                prediction = artifact.model(buffer)[:end-start].cpu().numpy()
                result[start:end] = prediction+artifact.offset
        return result
