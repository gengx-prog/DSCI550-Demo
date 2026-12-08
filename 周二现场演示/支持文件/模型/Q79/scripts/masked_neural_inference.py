"""Zero inactive standardized channels while preserving the full fixed neural input shape."""
import numpy as np
from neural_core import NeuralArtifact, nn_features, torch
from stable_neural_inference import FIXED_ROWS


def inactive_columns(active_indices, feature_count):
    active = np.asarray(active_indices)
    if active.ndim != 1 or active.dtype.kind not in 'iu' or not 0 < len(active) <= feature_count:
        raise ValueError('Require a nonempty integer feature-index vector')
    if not np.array_equal(active, np.unique(active)) or (active < 0).any() or (active >= feature_count).any():
        raise ValueError('Feature indices must be sorted, unique and within the full input')
    inactive = np.ones(feature_count, dtype=bool)
    inactive[active] = False
    return inactive


def mask_tensor_(tensor, active_indices, verify_rows=512):
    """Mutate an owned, already-normalized tensor; verify both zeros and preserved channels."""
    if tensor.ndim != 2 or tensor.dtype != torch.float32 or not tensor.is_contiguous() or not len(tensor):
        raise ValueError('Require a nonempty contiguous float32 input tensor')
    inactive = inactive_columns(active_indices, tensor.shape[1])
    ids = np.unique(np.linspace(0, len(tensor)-1, min(verify_rows, len(tensor)), dtype=np.int64))
    if not len(ids):
        raise ValueError('Require at least one verification row')
    index = torch.as_tensor(ids, dtype=torch.long, device=tensor.device)
    expected = tensor.index_select(0, index).cpu().numpy().copy()
    expected[:, inactive] = 0.
    if inactive.any():
        columns = torch.as_tensor(np.flatnonzero(inactive), dtype=torch.long, device=tensor.device)
        tensor.index_fill_(1, columns, 0.)
    np.testing.assert_array_equal(tensor.index_select(0, index).cpu().numpy(), expected)
    return {'rows': len(tensor), 'feature_count': tensor.shape[1], 'active_features': int((~inactive).sum()),
        'masked_features': int(inactive.sum()), 'verified_rows': len(ids), 'max_input_error': 0.,
        'mask_order': 'After original float32 scaling, NaN imputation and clipping', 'full_input_shape_preserved': True}


class MaskedFixedShapeNeural:
    def __init__(self, artifact, active_indices=None):
        self.artifact, self.features = artifact, artifact.features
        indices = artifact.config.get('active_indices') if active_indices is None else active_indices
        self.inactive = inactive_columns(indices, len(self.features))
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('highest')

    @classmethod
    def load(cls, path, device=None):
        return cls(NeuralArtifact.load(path, device=device))

    def predict(self, frame, **kwargs):
        result = np.empty(len(frame), dtype=np.float32)
        if not len(frame):
            return result
        artifact = self.artifact
        artifact.model.eval()
        buffer = torch.zeros((FIXED_ROWS, len(self.features)), dtype=torch.float32, device=artifact.device)
        with torch.inference_mode():
            for start in range(0, len(frame), FIXED_ROWS):
                end = min(start+FIXED_ROWS, len(frame))
                values = nn_features(frame.iloc[start:end][self.features], artifact.mean, artifact.scale)
                if self.inactive.any():
                    values[:, self.inactive] = 0.
                buffer.zero_()
                buffer[:end-start].copy_(torch.from_numpy(values))
                prediction = artifact.model(buffer)[:end-start].cpu().numpy()
                result[start:end] = prediction+artifact.offset
        return result
