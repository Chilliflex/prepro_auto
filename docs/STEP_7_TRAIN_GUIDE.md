# Step 7 — Train a Model

Once your data is clean, Step 7 trains a model *on top of the exact pipeline you
just built* — and exports a single file that both cleans and predicts.
Everything you approved in Steps 1–6 comes along automatically, and PrePro Auto
makes sure the scores you see are honest.

> **The one thing to understand:** PrePro Auto re-fits your preprocessing
> *inside* the validation loop, so the test rows never leak into the features the
> model learns from. The numbers on the leaderboard are the numbers you'll
> actually get in production.

![The Train step in the workbench](screenshots/Train_Step7.png)

## 1. Choose your data source

- **From this cleaning session** — recommended. PrePro Auto uses your raw data
  and replays the recipe from Steps 1–6 for each fold. This is *leakage-safe by
  construction* (green banner).
- **Upload a cleaned dataset** — train on a file you already have (CSV, Parquet,
  Excel, JSON). PrePro Auto treats it as-is and shows an amber banner: because it
  didn't see your raw data or recipe, it can't verify that earlier steps didn't
  leak, so scores may be optimistic. It adds no target encoding of its own here.

![Leakage-safe vs trusted-input banners](screenshots/Train_Banners.png)

## 2. Tell PrePro Auto what you're predicting

- **Target column** — the column to predict.
- **Business goal** — a plain-English sentence. This is how PrePro Auto picks the
  *right* scoreboard metric: *"estimate the house price"* → RMSE; *"catch likely
  churn" / "detect fraud"* → PR-AUC (because the positive cases are rare and
  accuracy would mislead); *"score / rank credit risk"* → ROC-AUC.

You don't have to know any of that — describe the goal and PrePro Auto picks the
metric, then tells you why.

![Choosing the target and goal](screenshots/Train_Setup.png)

## 3. Preview the plan (optional)

Click **Suggest setup** to see, before any training runs: whether it's a
regression or classification problem, the metric PrePro Auto will rank by and the
reason, the class balance, and the candidate models with a one-line reason each.
The candidates are intentionally few and sensible — an interpretable baseline, a
random forest, and gradient boosting. There's no deep learning: for tabular data
it rarely beats boosting, and PrePro Auto favours models you can explain.

![The suggested setup](screenshots/Train_Suggest.png)

## 4. Train

Click **Train models**. For each candidate PrePro Auto cross-validates it on the
training split (re-fitting your preprocessing every fold) and then scores it once
on a held-out test set it never touched during selection. The leaderboard shows
the ranking metric, the held-out scores, and which model won — with a short
plain-English summary of *why* if you left explanations on.

![The leaderboard](screenshots/Train_Leaderboard.png)

## 5. Test it

In **Test it**, type raw feature values just as they'd arrive in production.
PrePro Auto runs them through the *whole* pipeline — cleaning then model — and
shows the prediction (and, for classification, the class probabilities). Missing
fields are handled by the same imputers from your recipe; unexpected extra
columns are ignored and listed.

![The test playground](screenshots/Train_Playground.png)

## 6. Export

Every export bundles your preprocessing **and** the model into one artifact —
PrePro Auto never gives you a model without the cleaning attached, because that's
how production predictions silently go wrong.

- **Bundle (.joblib)** — load it with two lines and call `.predict(...)`.
- **Standalone scorer (.py)** — a self-contained script needing only joblib and
  pandas; no PrePro Auto install where you deploy.
- **ONNX (.onnx)** — for cross-language / version-stable serving.

The bundle records the library versions, the chosen metric, the held-out scores,
the feature schema, and the leakage guarantee, so the model's provenance is fully
auditable later.

![Export options](screenshots/Train_Export.png)

---

### Doing the same thing in a notebook

```python
import prepro_auto

session = prepro_auto.launch_file(r"Bengaluru_House_Data.csv")
# ...clean in the workbench, and execute reviewed decisions...

res = session.train(target="price", business_goal="estimate house price", explain=True)
print(res)                                   # leaderboard
res.predict({"location": "Whitefield", "total_sqft": 1200, "bath": 2})
res.export("house_price_model.joblib")
```

Or train straight from a DataFrame / file you already cleaned:

```python
res = prepro_auto.train(my_clean_df, target="price")
```

When you train from a session, PrePro Auto uses the recipe — so the notebook is
just as leakage-safe as the workbench.
