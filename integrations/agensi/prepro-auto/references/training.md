# Phased supervised training

Run the helper file using the platform-supported delivery method described in setup.md. Use an exact target and an explicit prediction goal. Inspect current types, missingness, units, potential leakage and feature availability first. The bundled training spec illustrates the API using synthetic house rows; neither it nor the example dataset is a performance benchmark.

For a frontend that accepts location, bath, bedroom and square feet, keep those input units and the price target units meaningful during preparation. Learned scaling and encoding can be fitted inside the training pipeline. Inspect the exported contract and send the same feature representation at prediction time. Export the complete fitted pipeline, not a bare estimator. Training on already transformed inputs does not automatically recover their original representation or invert a transformed target.

Write a JSON spec in the user workspace, adapting [the example](../examples/training-spec.json). Useful fields: `target`, `problem_type` (`regression`/`classification`), `feature_columns`, `business_goal`, `models`, `training_mode` (`trusted`/`strict`), `test_size`, `cv_folds`, `random_state`, `time_column`, `group_column`, `tuning`, `tuning_iter`, `refit_on_full`.

`trusted` uses current prepared data, including manual edits; earlier all-data preprocessing can already have leaked information. `strict` replays supported cleaning inside folds from the raw upload and may exclude manually engineered features. The helper defaults to trusted when the spec omits mode; select it deliberately. Random splits suit independent observations, time splits forward prediction, and group splits unseen entities. Explain which production question the split measures. Do not use target-derived row filtering to inflate results.

```text
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" train-plan --spec "PATH_TO_WORKSPACE/train.json"
```

This calls split, candidate and tuning previews without fitting models. Inspect partitions, recommended candidates, proposed search ranges/cost and warnings. Choose a finite model/search budget; basic scikit-learn training is included. Optional XGBoost/LightGBM/CatBoost/ONNX require `prepro-auto[ml]`; Optuna tuning requires `optuna` in the workspace interpreter. Model IDs include `linear_regression`, `lasso`, `decision_tree`, `random_forest`; `linear` means Ridge rather than ordinary least squares. API schema/catalog is available at the running server's `/docs` and `/api/v1/ml/catalog`.

Once the concrete settings and compute budget are authorized:

```text
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" --timeout 600 compare --spec "PATH_TO_WORKSPACE/train.json" --approve
```

The helper forces `selection="manual"`: comparison fits candidates on training folds and returns CV results with a `run_id`. It does not evaluate every candidate on the test set. Explain variability, failures and cost. Select the CV winner or an explicitly chosen candidate after review:

```text
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" --timeout 600 select --run RUN_UUID --approve
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" report --run RUN_UUID
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" contract --run RUN_UUID
```

`select --model MODEL_ID` chooses another candidate before the test read. The server refuses a second champion evaluation for the same run. Do not repeat a comparison just to search for a better test result. Avoid UI/notebook writes during planning/comparison/selection; the helper checks the revision before selection but cannot lock the whole workflow. A timeout can leave an untracked run: inspect the UI/log before deciding whether to start another expensive fit. Pending comparisons disappear on server restart; finished runs/artifacts persist.

R-squared is a regression score that can be negative, not percentage accuracy. MAE/RMSE use target units. Do not compare a notebook CV score with a different held-out score, cleaned population, feature set or split as if they measured the same thing.

Create a JSON list of prediction objects using the actual contract, then:

```text
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" predict --run RUN_UUID --records "PATH_TO_WORKSPACE/prediction-rows.json"
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" export-model --run RUN_UUID --format joblib --output "PATH_TO_OUTPUT/model.joblib"
python scripts/prepro_auto_agent.py --workspace "PATH_TO_WORKSPACE" export-model --run RUN_UUID --format train_script --output "PATH_TO_OUTPUT/train.py"
```

Also supported: `forecast_html` evaluation chart and `onnx` when the complete fitted pipeline is convertible. ONNX is optional and not guaranteed for every estimator. Export a finished model plus its contract and report; retain dataset revision, split, target units and environment versions. The helper only accesses runs it created for that active job. Direct notebook training and custom estimator authoring remain available through PrePro Auto but are not automatic helper features.
