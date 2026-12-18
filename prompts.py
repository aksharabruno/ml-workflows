#-------------------------------------- STAGE LABELLING PROMPT --------------------------------------#

# Stage taxonomy aligned with Rajenthiram et al. 2025 ("AutoML: A Tertiary Study of
# Phases, Methods, Tools, and Frameworks"), extended with two code-level labels
# (environment_configuration, program_structure) for total line coverage.
STAGE_DEFINITIONS = """
## 1. Environment Configuration
   Sets up the conditions for computation; no data, features, or model flow through it.
   Includes: imports (ALWAYS env, even mid-file), runtime library config
   (`warnings.filterwarnings`, `gdal.UseExceptions()`), device selection
   (`torch.device(...)`, `cuda.is_available()`), random seeds (even mid-file),
   version asserts, CLI/argparse blocks including argument unpacking, Config-class
   unpacking, bare constants/config blocks (`BATCH_SIZE = 32`, `EPOCHS = 10`, paths)
   WHOSE VALUES FEED SEVERAL DIFFERENT STAGES — keep such a block together, do NOT
   split it by usage. But a dict or constants group consumed by a SINGLE call
   (a `params = {...}` dict passed to `lgb.train`/`model.fit`) is NOT env_config —
   it follows data flow to its consumer (usually model_generation) — and
   experiment-tracking SETUP (TensorBoard/MLflow/wandb init, logdir creation),
   and loading pretrained PROCESSING artifacts — tokenizers/vectorizers via
   `from_pretrained` or hub fetch (loading a pretrained MODEL, by contrast,
   is model_generation).
   NOT env: plot styling (`sns.set`, `rcParams`) — that belongs to the stage whose
   plot it styles; moving a model/tensor to a device (`model.to(device)`) — that
   belongs to the model/tensor's stage.
   Examples: `import torch`, `torch.manual_seed(42)`, `parser.add_argument(...)`,
             `BATCH_SIZE = Config.BATCH_SIZE`, `LR = 3e-4`, `mlflow.set_experiment(...)`

## 2. Data Preparation
   Loading, cleaning, exploring, and transforming data into model-ready form.
   Includes: reading files/databases/cloud datasets, synthetic data generation,
   handling missing values (`np.nan_to_num`, `df.fillna`), EDA plots and profiling,
   scaling/normalization, encoding of features AND targets (`to_categorical(y)`,
   `LabelEncoder` on y), format conversions (reshape, astype, `torch.tensor(x)`,
   `lgb.Dataset(...)`), image/tensor transform pipelines INCLUDING augmentation
   (Resize, ToTensor, Normalize, RandomFlip/Rotation/ColorJitter — ALL data_preparation),
   train/test/validation splitting (incl. K-fold splits), Dataset wrappers and
   DataLoader setup.
   Examples: `pd.read_csv(...)`, `transforms.Compose([...])`, `train_test_split(...)`,
             `StandardScaler().fit_transform(X)`, `DataLoader(...)`, `random_split(...)`

## 3. Feature Engineering
   Selecting, constructing, or extracting features to improve the input representation.
   Includes: feature selection (incl. manually picking a column subset), feature
   construction, extraction (PCA, dimensionality reduction), text tokenization /
   vectorization, and embedding-matrix construction.
   NOT included: scaling/normalization, label encoding, or transform pipelines —
   those are data preparation.
   Examples: `SelectKBest(k=10)`, `PCA(n_components=10)`, `tokenizer(texts, ...)`,
             `TfidfVectorizer().fit_transform(corpus)`, `X = df[['col1', 'col2']]`

## 4. Model Generation
   Defining the model, training it, tuning it, saving/restoring it.
   Includes: model/architecture instantiation (incl. custom nn.Module classes),
   compile/fit calls, hand-rolled training loops, optimizers/schedulers/criteria,
   hyperparameter search, decision logic that STEERS training (early stopping,
   best-model tracking), checkpoint saving AND loading/auto-resume
   (`torch.save`, `save_pretrained`, `load_model` before/for training),
   and PER-EPOCH VALIDATION INSIDE THE TRAINING LOOP — computing val loss/accuracy
   each epoch is training monitoring, NOT model_evaluation. Training-accuracy
   tracking inside the loop is likewise model_generation.
   Examples: `keras.Sequential([...])`, `model.fit(...)`, `loss.backward()`,
             `GridSearchCV(...)`, `torch.save(checkpoint, path)`,
             `val_ret = test(validation_loader, ...)  # inside epoch loop`

## 5. Model Evaluation
   Assessing the trained model AFTER training completes: predictions for scoring,
   metrics on held-out data, and reporting.
   Includes: post-training `.predict`/`.evaluate` on test data, metric calls
   (`accuracy_score`, `f1_score`, `classification_report`, `confusion_matrix`),
   metric HELPER function defs (`def correct(...)`, `def compute_metrics(...)`) even
   when also called during training, training-history plots after training
   (`plt.plot(history['loss'])` — model_evaluation, NOT model_generation),
   confusion-matrix/ROC plots, and result reporting/export.
   A script whose only validation happens inside the training loop has NO
   model_evaluation block — that is normal.
   Examples: `model.evaluate(X_test, y_test)`, `accuracy_score(y_test, y_pred)`,
             `plt.plot(history['val_loss'])`, `classification_report(...)`

## 6. Program Structure
   Lines whose syntactic scope spans multiple stages. EXACTLY these cases:
   (a) the def/return lines of a function whose body spans multiple stages
       (`def main():`, `def train():` wrapping config→data→model→eval),
   (b) `if __name__ == "__main__":` and the bare call under it,
   (c) top-level calls that invoke a multi-stage function (`main()`, `train()`).
   NOT program_structure: single-stage function defs (a pure `def train_epoch()` is
   model_generation; a pure `def test()` is model_evaluation — label functions by
   their CONTENT), argparse blocks (env), calls to single-stage functions (label
   by the called function's stage), and try/except or with blocks whose body is a
   single stage (a try around tracking setup is environment_configuration).
   Examples: `def main():`, `if __name__ == "__main__":`, `    main()`
"""

def build_chunk_prompt(source: str, chunks) -> str:
    lines = source.splitlines()
    parts = []
    for c in chunks:
        text = "\n".join(lines[c["start"] - 1:c["end"]])
        if c["llm"]:
            tag = f'CHUNK {c["id"]} (lines {c["start"]}-{c["end"]}) — LABEL THIS:'
        elif c["auto_label"]:
            tag = (f'chunk {c["id"]} (lines {c["start"]}-{c["end"]}) — '
                   f'already labeled: {c["auto_label"]}')
        else:
            tag = (f'chunk {c["id"]} (lines {c["start"]}-{c["end"]}) — '
                   f'derived automatically, do not label')
        parts.append(f"### {tag}\n{text}")
    chunk_listing = "\n\n".join(parts)
    need = [str(c["id"]) for c in chunks if c["llm"]]

    return f"""
You are an ML pipeline stage classifier. The script below has been pre-split
into chunks by a parser. Assign exactly one stage to every chunk marked
"LABEL THIS". Do not invent line numbers — chunk boundaries are fixed.

## The 6 valid stage labels (use ONLY these exact strings):
- "environment_configuration"
- "data_preparation"
- "feature_engineering"
- "model_generation"
- "model_evaluation"
- "program_structure"

## Stage definitions:
{STAGE_DEFINITIONS}

## Labeling rules:
- A chunk that computes something belongs to the stage that CONSUMES its
  output (a params dict used by a fit call -> model_generation; a path used by
  read_csv -> data_preparation; `num_labels = len(set(labels))` used by the
  model constructor -> model_generation). Multiple consumers -> FIRST consumer.
- Constants/config blocks whose values feed several different stages ->
  environment_configuration. A dict consumed by a single call follows data
  flow to that call.
- Training-loop chunks: per-epoch validation, early stopping, checkpointing,
  and training-accuracy tracking inside the loop are model_generation. Only
  post-training scoring on held-out data is model_evaluation. Post-fit
  decision-threshold selection on VALIDATION data is tuning -> model_generation;
  diagnostics reported on training data (OOB, train-set confusion) ->
  model_evaluation.
- Functions/classes are labeled by their CONTENT, not their call site.
  Metric helper defs -> model_evaluation. Training-history plots after
  training -> model_evaluation.
- Use the whole script for context, not chunks in isolation.

## The script, in chunks:
{chunk_listing}

## Output
"ml_problem" must be one of: "classification-binary", "classification-multiclass", "regression", "clustering", "other".
"models" is the list of model class(es) the script trains, named EXACTLY as they
appear in the code (e.g. "RandomForestClassifier", "XGBClassifier", "keras.Sequential",
or the name of a custom nn.Module subclass). Use [] if the script trains no model.
Return ONLY a JSON object, no markdown, no explanation:
{{
    "is_ml_training_workflow": true,
    "ml_problem": "classification",
    "models": ["RandomForestClassifier"],
    "chunk_labels": {{ {", ".join(f'"{i}": "<stage>"' for i in need[:3])}, ... }}
}}
"chunk_labels" must contain every chunk id marked LABEL THIS: {", ".join(need)}
"""






#-------------------------------------- HYPERPARAMETER PROMPT --------------------------------------#

def build_hyperparam_prompt(model_gen_block: str, models=None) -> str:
    """LLM-first identification over the model_generation lines.

    The model READS the model_generation source (with real line numbers) and
    returns which arguments are training hyperparameters -- each with the model it
    configures, the line its value lives on, and HOW the value is expressed. It
    does NOT filter a pre-made candidate list, and the deterministic resolver --
    not the model -- owns every value (design section 4, 5). `value_seen` is a
    courtesy cross-check only; code re-reads the real literal from the AST.

    We deliberately do NOT inject a hand-curated per-model knob catalog: the model
    reads real code and already knows the sklearn/XGBoost/LightGBM/CatBoost APIs,
    and positional args are named deterministically by inspect.signature in the
    resolver. GT precision/recall decides whether any sourced hint is ever needed.
    """
    model_list = ", ".join(models) if models else "(see the code)"

    return f"""
You are a hyperparameter extractor for classical-ML training scripts
(scikit-learn, XGBoost, LightGBM, CatBoost). Below are ONLY the lines our pipeline
labeled `model_generation`, each prefixed with its real source line number. Read
them with full understanding of the library APIs and report every TRAINING
HYPERPARAMETER the author set.

## What IS a training hyperparameter
A value the author CHOSE (not learned from data, not dictated by the data's shape)
that controls the model's structure or the training process and that one would
plausibly tune: e.g. n_estimators, max_depth, learning_rate, C, alpha, kernel,
penalty, solver, subsample, num_leaves, regularization strength, etc.

## What is NOT (do NOT report these)
- The model/estimator object itself (`XGBClassifier(...)` as a whole) -- only its
  configuration arguments are hyperparameters.
- Task-declaration arguments whose VALUE changes which ML problem the model solves,
  not how well it solves it. The canonical case is `objective` (LightGBM alias:
  `application`): `XGBClassifier(objective="binary:logistic")` is a classifier but
  `objective="reg:squarederror"` is a regressor, and `LGBMModel(objective="regression")`
  vs `"binary"` is a different task entirely. Changing one of these redefines the
  script's ml_problem, so it is a task declaration, not a hyperparameter one would
  tune within a fixed problem. Exclude it. (This does NOT apply to categorical knobs
  that keep the task the same, e.g. `solver="lbfgs"`, `criterion="gini"`,
  `loss="hinge"` -- those stay classification/regression and are ordinary knobs.)
- Reproducibility seeds: `random_state`, `seed`, `random_seed`.
- Plumbing: `n_jobs`, `verbose`, `verbosity`, `silent`, file/checkpoint paths,
  device, dtype, logging cadence.
- Values dictated by the data: counts/dimensions derived from the dataset.
- Data-split / preprocessing knobs (`test_size`, `train_size`) -- out of scope.
- Metrics, scores, predictions.

## How to report the location of each value (this drives a deterministic resolver)
For each hyperparameter, give its `lineno` = the line where the model's
constructor/call STARTS. For a multi-line call, that is the OPENING line (e.g. the
`LogisticRegression(` line), NOT the line the individual kwarg sits on -- so every
knob of one call shares the same lineno. `passed_as`:
- "keyword"    -- a keyword argument, e.g. `XGBClassifier(n_estimators=100)`.
                 Also use "keyword" for a value inside a params DICT that is later
                 unpacked (`params = {{"n_estimators":100}}; XGBClassifier(**params)`)
                 -- point `lineno` at the `XGBClassifier(**params)` CALL line (the
                 resolver walks back to the dict to read the value).
- "positional" -- a positional constructor arg, e.g. `Lasso(0.01)`. INFER the
                 parameter name from the library signature (slot 0 of Lasso is
                 `alpha`); the resolver will confirm it.
- "reference"  -- the value is another variable, e.g. `fit(learning_rate=lr)`.
                 Put that variable name in `ref` (`"lr"`).
- "attribute"  -- the value is an attribute/config lookup, e.g.
                 `C=CONFIG.reg_C`. Put the expression in `ref` (`"CONFIG.reg_C"`).
`value_seen` = the literal value if it is visibly a literal, else null. This is
only a cross-check -- never guess or compute it.

Models this script trains: {model_list}

## The model_generation lines:
{model_gen_block}

## Output
Return ONLY a JSON object, no markdown, no commentary:
{{
  "hyperparameters": [
    {{"name":"n_estimators","model":"XGBClassifier","lineno":160,"passed_as":"keyword","value_seen":100}},
    {{"name":"alpha","model":"Lasso","lineno":89,"passed_as":"positional","value_seen":0.01}},
    {{"name":"C","model":"LogisticRegression","lineno":20,"passed_as":"reference","ref":"reg_c","value_seen":null}}
  ]
}}
If the script sets no training hyperparameters, return {{"hyperparameters": []}}.
"""




#-------------------------------------- METRIC PROMPT --------------------------------------#

def build_metric_prompt(model_eval_block: str, ml_problem=None, models=None) -> str:
    """LLM-first identification over the model_evaluation lines.

    Identifying a reported metric is a MEANING problem: the set of metric
    functions is open-ended, method semantics (`.score`/`.evaluate`/`.compute`)
    depend on the library, custom wrappers hide the real call behind indirection,
    derived metrics (`rmse = sqrt(mse)`) are a judgment, and hand-written formulas
    can't be recognised from variable names. So the model READS the eval source
    (with real line numbers) and reports every reported metric in ANY form, mapping
    each to the closed ExtremeXP semanticType enum. Deterministic code only anchors
    each claim to a real line and validates the enum (metrics module).
    """
    problem = ml_problem or "(see the code)"
    model_list = ", ".join(models) if models else "(see the code)"

    return f"""
You are a metric extractor for ML training scripts. Below are ONLY the lines our
pipeline labeled `model_evaluation`, each prefixed with its real source line
number. This extractor feeds ExtremeXP, which understands ONLY 5 metric types, so
report every evaluation metric the script computes **that maps to one of those 5
types** — and SKIP the rest.

## What IS an in-scope metric
A quantity computed to ASSESS the trained model's quality on data AND that is one of
the 5 ExtremeXP types below. Recognise it no matter how it is expressed:
- a named metric call: `accuracy_score(...)`, `f1_score(...)`, `precision_score(...)`,
  `recall_score(...)`
- a method whose result is one of the 5 types: `model.score(...)`,
  `model.evaluate(...)`, a HuggingFace `metric.compute(...)`
- a value produced inside a CUSTOM WRAPPER the author wrote (e.g.
  `m = evaluate_model(model, X_test, y_test)`) — report the typed metric(s) it yields
- a HAND-WRITTEN formula: `prec = tp / (tp + fp)` is precision, `correct / total` is
  accuracy — in scope even with no library call (recognising these is why this is a
  model, not a lookup table)
- training wall-clock time measured around `.fit()` (e.g. `t = time.time() - start`)
  → `Model_TrainingTime`

## What is NOT (do NOT report these)
- **Metrics with no ExtremeXP type: RMSE, MSE, MAE, R2, ROC-AUC, log-loss, MAPE, and
  anything else outside the 5 types below.** They may be genuine metrics, but
  ExtremeXP cannot bind them, so they are OUT OF SCOPE here — do not report them,
  even a derived `mean_squared_error(...) ** 0.5` (RMSE).
- Non-scalar reports that have no single value: `confusion_matrix`,
  `classification_report`, `multilabel_confusion_matrix` (diagnostics, not a scalar
  the grammar can bind). A typed metric (e.g. F1) that appears ONLY inside such a
  bundle is not separately reported.
- Predictions themselves (`.predict(...)`), probabilities, or plots.
- Loss values monitored DURING training (per-epoch train/val loss inside the
  loop) — those are training monitoring, not post-training evaluation.
- Config settings named like a metric (`eval_metric=`, a LightGBM `"metric":{{...}}`).
- Hyperparameters, data, or model objects.

## semanticType — choose EXACTLY one of these 5 (there is no "null"/other)
If a computed quantity fits none of these, it is OUT OF SCOPE — do not report it.
Do NOT invent new types.
- "ML_Accuracy"        accuracy / balanced accuracy / top-k accuracy
- "ML_Precision"       precision
- "ML_Recall"          recall / sensitivity
- "ML_F1Score"         F1
- "Model_TrainingTime" training wall-clock time

## kind
- "single-value"  a final scalar (the usual case)
- "series"        a per-epoch / per-fold curve of values

## How to report each metric (this drives a deterministic anchor)
- `name`       the variable it is bound to (`acc`, `rmse`), else a short label.
- `metric_fn`  the callee (`accuracy_score`, `evaluate`, `compute`) or, for a
               hand-written metric, the expression (`tp/(tp+fp)`, `correct/total`).
- `semantic_type`  EXACTLY one of the 5 above (never null — untyped metrics are not
               reported at all).
- `kind`       "single-value" or "series".
- `lineno`     the real line where the metric is COMPUTED. For a metric computed
               inside an in-file wrapper, point at the computation inside the
               wrapper; for an imported wrapper you can't see into, point at the
               call site.

This script's ml_problem: {problem}. Models it trains: {model_list}.

## The model_evaluation lines:
{model_eval_block}

## Output
Return ONLY a JSON object, no markdown, no commentary:
{{
  "metrics": [
    {{"name":"acc","metric_fn":"accuracy_score","semantic_type":"ML_Accuracy","kind":"single-value","lineno":172}},
    {{"name":"prec","metric_fn":"tp/(tp+fp)","semantic_type":"ML_Precision","kind":"single-value","lineno":118}}
  ]
}}
If the script computes no in-scope (typed) evaluation metrics, return {{"metrics": []}}.
"""
