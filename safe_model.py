"""Load only the exact, vetted research baseline. Never deserialize user uploads."""
from __future__ import annotations

import hashlib
import hmac
import io
import pickle
import zlib
from pathlib import Path

import joblib
import sklearn
from joblib.numpy_pickle import NumpyUnpickler

MODEL_SHA256 = "1422cc3e980e56253ab3f9522fbcbba070fae3cf74a08596750fe42294d8ab5f"
SKLEARN_VERSION = "1.6.1"
JOBLIB_VERSION = "1.5.3"
MODEL_SIZE = 998_284
RAW_LIMIT = 4_000_000
_ALLOWED = {
    ("sklearn.pipeline", "Pipeline"),
    ("sklearn.feature_extraction.text", "TfidfVectorizer"),
    ("sklearn.feature_extraction.text", "TfidfTransformer"),
    ("sklearn.svm._classes", "LinearSVC"),
    ("joblib.numpy_pickle", "NumpyArrayWrapper"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy", "float64"),
    ("numpy._core.multiarray", "scalar"),
}

class _BaselineUnpickler(NumpyUnpickler):
    def find_class(self, module: str, name: str):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"Unexpected serialized model type: {module}.{name}")
        return super().find_class(module, name)

def load_verified_model(path: str | Path):
    """Check exact bundled bytes, versions and expected estimator topology before use."""
    path = Path(path)
    if sklearn.__version__ != SKLEARN_VERSION or joblib.__version__ != JOBLIB_VERSION:
        raise RuntimeError(
            f"This baseline needs scikit-learn {SKLEARN_VERSION} and joblib {JOBLIB_VERSION}. "
            "Run the pinned JobShield setup before starting."
        )
    if path.stat().st_size != MODEL_SIZE:
        raise ValueError("Wrong model size: restore the original bundled model.")
    payload = path.read_bytes()
    if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), MODEL_SHA256):
        raise ValueError("Model checksum differs: restore the original bundled model.")
    d = zlib.decompressobj()
    raw = d.decompress(payload, RAW_LIMIT)
    if not d.eof or d.unused_data or d.unconsumed_tail or not raw:
        raise ValueError("Unexpected stored model compression.")
    m = _BaselineUnpickler(str(path), io.BytesIO(raw), ensure_native_byte_order=True).load()
    vectorizer = m.named_steps["tfidf"]
    estimator = m.named_steps["classifier"]
    if (type(m).__name__ != "Pipeline" or list(m.named_steps) != ["tfidf", "classifier"] or
            type(vectorizer).__name__ != "TfidfVectorizer" or type(estimator).__name__ != "LinearSVC" or
            estimator.C != 1 or tuple(estimator.classes_) != (0, 1) or
            estimator.coef_.shape != (1, len(vectorizer.vocabulary_))):
        raise ValueError("Model shape or configuration differs from the documented baseline.")
    return m
