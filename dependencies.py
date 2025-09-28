# dependencies.py
# Optional heavy imports will be guarded
MLFLOW_AVAILABLE = False
SHAP_AVAILABLE = False
LIME_AVAILABLE = False
RIVER_AVAILABLE = False
DICE_AVAILABLE = False
SKLEARN_GENETIC_AVAILABLE = False
DASH_AVAILABLE = False
HF_AVAILABLE = False

try:
    import mlflow
    from mlflow.models.signature import infer_signature
    from mlflow.tracking import MlflowClient
    import mlflow.sklearn  # noqa: F401
    MLFLOW_AVAILABLE = True
except Exception:
    mlflow = None
    MlflowClient = None
    infer_signature = None
    MLFLOW_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    shap = None
    SHAP_AVAILABLE = False

try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except Exception:
    lime = None
    LIME_AVAILABLE = False

try:
    from river.drift import ADWIN, PageHinkley
    RIVER_AVAILABLE = True
except Exception:
    ADWIN = None
    PageHinkley = None
    RIVER_AVAILABLE = False

try:
    import dice_ml
    from dice_ml import Dice
    DICE_AVAILABLE = True
except Exception:
    dice_ml = None
    Dice = None
    DICE_AVAILABLE = False

try:
    from sklearn_genetic import GASearchCV
    from sklearn_genetic.space import Integer
    SKLEARN_GENETIC_AVAILABLE = True
except Exception:
    GASearchCV = None
    Integer = None
    SKLEARN_GENETIC_AVAILABLE = False

# Dash for dashboard (optional at runtime)
try:
    import dash
    from dash import dcc, html, Input, Output
    DASH_AVAILABLE = True
except Exception:
    dash = None
    dcc = html = Input = Output = None
    DASH_AVAILABLE = False

# Dataset loader
try:
    from datasets import load_dataset
    HF_AVAILABLE = True
except Exception:
    load_dataset = None
    HF_AVAILABLE = False

# NLTK optional utilities
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    try:
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('punkt', quiet=True)
        stop_words = set(stopwords.words('english'))
        lemmatizer = WordNetLemmatizer()
    except Exception:
        stop_words = set()
        lemmatizer = None
except Exception:
    stop_words = set()
    lemmatizer = None