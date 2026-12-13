from app import app, META

c = app.test_client()
assert c.get("/health").json == {"status": "ok"}
page = c.get("/")
assert page.status_code == 200 and "Value range: 9.71 - 39.28".encode() in page.data
assert "ԿԱՆԽԱՏԵՍԵԼ".encode() in page.data

# typical benign-looking and malignant-looking cases from the dataset
from sklearn.datasets import load_breast_cancer
d = load_breast_cancer(as_frame=True)
cols = [f["column"] for f in META["features"]]
for idx in (0, 19):  # sample 0 is malignant, sample 19 is benign
    row = d.data.iloc[idx][cols]
    form = {f["key"]: str(row[f["column"]]) for f in META["features"]}
    r = c.post("/predict", data=form)
    assert r.status_code == 200 and "Prediction" in r.text
    print("true:", d.target_names[d.target.iloc[idx]],
          "->", "malignant" if "result malignant" in r.text else "benign")

bad = c.post("/predict", data={f["key"]: "abc" for f in META["features"]})
assert bad.status_code == 400
api = c.post("/api/predict", json={f["key"]: 10 for f in META["features"]})
assert api.status_code == 200
print("All tests passed")
