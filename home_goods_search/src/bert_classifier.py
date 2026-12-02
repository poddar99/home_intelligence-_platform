"""Optional: fine-tune DistilBERT for query category classification (needs: torch, transformers). Use `--bert`."""
from __future__ import annotations
import numpy as np


def train_bert(tr, te, model_name="distilbert-base-uncased", epochs=4, bs=32, lr=5e-5):
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    classes = sorted(tr.query_category.unique()); c2i = {c: i for i, c in enumerate(classes)}
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(classes))
    dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev)
    enc = lambda texts: tok(list(texts), padding=True, truncation=True, max_length=32, return_tensors="pt")
    y = torch.tensor([c2i[c] for c in tr.query_category]); X = list(tr["query"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(len(X)); tot = 0
        for s in range(0, len(X), bs):
            ix = perm[s:s + bs]; b = {k: v.to(dev) for k, v in enc([X[i] for i in ix]).items()}
            loss = model(**b, labels=y[ix].to(dev)).loss; loss.backward(); opt.step(); opt.zero_grad(); tot += loss.item()
        print(f"[bert] epoch {ep + 1}/{epochs} loss={tot / max(1, len(X) // bs):.4f}")
    model.eval(); preds = []
    with torch.no_grad():
        for s in range(0, len(te), 128):
            b = {k: v.to(dev) for k, v in enc(te["query"].iloc[s:s + 128]).items()}
            preds += model(**b).logits.argmax(-1).cpu().tolist()
    yt = [c2i.get(c, -1) for c in te.query_category]
    return {"accuracy": float(accuracy_score(yt, preds)), "macro_f1": float(f1_score(yt, preds, average="macro"))}
