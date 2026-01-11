# detector/views.py
from django.shortcuts import render
from django.conf import settings
import os
import joblib
import re
from collections import Counter

# Helper: simple tokenizer to match dataset tokens
TOKEN_RE = re.compile(r"[A-Za-z0-9]+")  # tokens of letters+digits (matches many of your CSV token names)
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
NUMBER_RE = re.compile(r"\b\d+(?:[\.,]\d+)?\b")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, 'ml_model', 'model.pkl')

# Load artifact
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH} — run trainedmodel.py first.")

artifact = joblib.load(MODEL_PATH)
model = artifact['model']
feature_columns = list(artifact['feature_columns'])  # list of tokens expected

# normalize feature column names to lowercase (dataset tokens likely lowercase)
feature_columns_lower = [c.lower() for c in feature_columns]
feature_index = {c:i for i,c in enumerate(feature_columns_lower)}  # map token->index

def text_to_feature_vector(text):
    """
    Convert free text to numeric feature vector compatible with training features:
    - count occurrences of tokens that match feature columns
    - also map simple tokens like 'http' if present (because dataset may have token 'http')
    """
    # safety
    if not isinstance(text, str):
        return None

    s = text.lower()

    # replace URLs and emails with special tokens (dataset often contains 'http' as token)
    has_url = 1 if URL_RE.search(s) else 0
    s = URL_RE.sub(' ', s)
    s = EMAIL_RE.sub(' ', s)
    s = NUMBER_RE.sub(' ', s)

    # extract tokens (alphanumeric)
    tokens = TOKEN_RE.findall(s)

    # count
    counts = Counter(tokens)

    # Build vector in the order of feature_columns
    vec = [0.0] * len(feature_columns_lower)
    for tok, cnt in counts.items():
        if tok in feature_index:
            vec[feature_index[tok]] = float(cnt)

    # If dataset contains a token for http or link or url, set it if URL was present
    for url_token in ('http', 'www', 'url', 'link'):
        if url_token in feature_index and has_url:
            vec[feature_index[url_token]] = vec[feature_index[url_token]] + 1.0

    return [vec]  # return as 2D array-like for model.predict

def index(request):
    result = None
    message = ""

    if request.method == "POST":
        message = request.POST.get("message", "")
        if not isinstance(message, str) or message.strip() == "":
            result = "⚠️ Please enter some text to analyze."
        else:
            message = message.strip()
            # convert to numeric vector
            vec = text_to_feature_vector(message)
            if vec is None:
                result = "Error: could not process input text."
            else:
                try:
                    pred = model.predict(vec)[0]
                    # adapt label format: 1->Spam (assuming dataset used 1 as spam)
                    if str(pred).lower() in ("1", "spam"):
                        result = "Spam"
                    else:
                        result = "Not Spam"
                except Exception as e:
                    result = f"Error during prediction: {e}"

    return render(request, "index.html", {"result": result, "message": message})
