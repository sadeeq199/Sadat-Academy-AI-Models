"""Frozen SADAT M2 E1 inference interface. Only load trusted artifacts."""
from pathlib import Path
import joblib
import sadat_m2_preprocessing_v1  # required by serialized FunctionTransformer

LABELS = ('الدكتور المختص', 'رئيس القسم المختص', 'الكنترول', 'شئون الطلبة', 'رعاية الشباب')
_MODEL = None
MODEL_PATH = Path(__file__).resolve().parents[1] / 'artifacts' / 'e1_validation_model.joblib'

def load_model() -> None:
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f'Missing model artifact: {MODEL_PATH}')
        _MODEL = joblib.load(MODEL_PATH)

def predict(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError('M2 input must be a string')
    if not text.strip():
        raise ValueError('M2 input must not be empty')
    load_model()
    label = str(_MODEL.predict([text])[0])
    if label not in LABELS:
        raise ValueError(f'Classifier returned a noncanonical label: {label!r}')
    return label
