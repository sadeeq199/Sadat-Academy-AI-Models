# SADAT M2 — Integration handoff (two models only)
Python 3.13.5 / scikit-learn 1.8.0 were used for the saved artifact. From the extracted project root, install dependencies:

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

```python
from model_2.inference import load_model, predict
load_model()  # once at backend startup
label = predict(summary)  # M1-generated Arabic administrative summary
```
Input: nonempty MSA administrative summary (str). Output: one canonical label (str): الدكتور المختص; رئيس القسم المختص; الكنترول; شئون الطلبة; رعاية الشباب.
Keep the directory layout and preprocessing module unchanged. No retraining or extra preprocessing is required. Only load trusted joblib files.

Pipeline: raw complaint -> M1 -> summary -> M2 -> recommended department. Backend retains original complaint and handles exceptions by routing to manual review; no M3. Final decision remains human. M1 and backend are not included. Synthetic-data evaluation does not establish real-world or end-to-end accuracy.
