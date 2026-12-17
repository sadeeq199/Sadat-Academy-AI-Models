import re, unicodedata
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import FunctionTransformer

PREPROCESS_VERSION = 'M2_PREPROCESSING_V1.0'
def conservative_preprocess(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError('Expected a string')
    text = unicodedata.normalize('NFC', text)
    text = text.replace('\u0640', '')
    return re.sub(r'\s+', ' ', text).strip()


EXPERIMENT_VERSION = 'M2_EXPERIMENT_V1.0'
WORD = dict(ngram_range=(1,2), sublinear_tf=True, min_df=2, max_df=1.0,
            lowercase=False, strip_accents=None, token_pattern=r'(?u)\b\w\w+\b')
CHAR = dict(analyzer='char', ngram_range=(3,5), sublinear_tf=True,
            min_df=2, max_df=1.0, lowercase=False, strip_accents=None)

def build_e1():
    return Pipeline([
        ('preprocess', __import__('sklearn').preprocessing.FunctionTransformer(
            conservative_preprocess, validate=False)),
        ('features', TfidfVectorizer(**WORD)),
        ('classifier', LinearSVC(C=1.0, class_weight=None, random_state=20261029)),
    ])

def build_e2():
    return Pipeline([
        ('preprocess', __import__('sklearn').preprocessing.FunctionTransformer(
            conservative_preprocess, validate=False)),
        ('features', FeatureUnion([
            ('word', TfidfVectorizer(**WORD)),
            ('char', TfidfVectorizer(**CHAR)),
        ])),
        ('classifier', LinearSVC(C=1.0, class_weight=None, random_state=20261029)),
    ])

# WARNING: sklearn FunctionTransformer expects a batch, not one scalar.
# The adapter below is batch-safe and is what we use in the actual pipelines.
def preprocess_batch(texts):
    return [conservative_preprocess(t) for t in texts]

def build_pipeline(with_chars=False):
    features = (FeatureUnion([('word', TfidfVectorizer(**WORD)),
                              ('char', TfidfVectorizer(**CHAR))]) if with_chars
                else TfidfVectorizer(**WORD))
    from sklearn.preprocessing import FunctionTransformer
    return Pipeline([('preprocess', FunctionTransformer(preprocess_batch, validate=False)),
                     ('features', features),
                     ('classifier', LinearSVC(C=1.0, class_weight=None, random_state=20261029))])

