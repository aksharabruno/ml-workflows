# What is a reported metric — extraction rules

Companion to `HYPERPARAMETER_RULES.md`, for the **metric** side of StageLift
extraction (deliverable 1). Hyperparameters are *inputs* to training; metrics are
*outputs* — quantities the script computes to judge the trained model. This doc is
the precise, checkable definition the ground-truth labeling follows, so two people
(or Claude vs. a human) agree on what counts.

Scope note: this governs **identification** (is this an in-scope reported metric,
and what is it?). The extractor exists to populate ExtremeXP `define metric`s, so
scope is tied directly to what ExtremeXP can express (§1 criterion 4, §3).

---

## 1. Definition

A **reported metric** is a scalar quantity the script computes to **assess the
trained model's quality on data**, surfaces (prints, logs, returns, stores), **and
that maps to one of the 5 ExtremeXP semantic types**. All of:

1. **Assesses the model, not the data or the training process.** It measures how
   good the *fitted* model is, not a property of the dataset and not a knob that
   configured training.
2. **Computed after/around fitting, on data.** Produced by evaluating the trained
   model — on a test/validation split, or on the training split as a reported score
   (not a per-step loss emitted *during* the optimisation loop; see §2).
3. **Reducible to a single value** (a scalar, or a scalar per fold/epoch → a
   `series`). A non-scalar diagnostic (a matrix, a multi-metric text report) is not
   a metric the grammar can bind.
4. **Maps to one of the 5 ExtremeXP `semanticType` values** (§3.1): `ML_Accuracy`,
   `ML_Precision`, `ML_Recall`, `ML_F1Score`, `Model_TrainingTime`. **A metric that
   fits 1–3 but has no ExtremeXP type — RMSE, MSE, MAE, R², ROC-AUC, log-loss,
   MAPE — is OUT OF SCOPE and is NOT extracted.** ExtremeXP has nothing to bind it
   to, so for this project it isn't a metric we report. (This is a deliberate
   scope decision: the extractor feeds ExtremeXP, and ExtremeXP only consumes the 5
   types.)

If a quantity fails any one of these four, it is not a reported metric here.

### 1.1 A metric may be expressed in any of these forms — recognise them all
You must recognise the form to judge it; then criterion 4 keeps only the typed ones.
- **Named metric call:** `accuracy_score(...)`, `f1_score(...)`, `precision_score(...)`,
  `recall_score(...)`. (A named call with no ExtremeXP type, e.g. `r2_score(...)`,
  `roc_auc_score(...)`, is recognised but dropped by criterion 4.)
- **Method:** `model.score(...)`, `model.evaluate(...)`, a HuggingFace
  `metric.compute(...)` — kept when what it yields is one of the 5 types.
- **Value produced inside a custom wrapper** the author wrote
  (`m = evaluate_model(model, X_test, y_test)`) — the typed metric(s) it computes
  count, located at the computation inside the wrapper.
- **Hand-written formula:** `prec = tp / (tp + fp)` is precision, `correct / total`
  is accuracy — these are in scope even with no library call, and recognising them
  is the main reason this is LLM-first rather than a name lookup.
- **Training wall-clock time** measured around `.fit()`
  (`t = time.time() - start`) → `Model_TrainingTime`.
- **Derived metric** (`rmse = mean_squared_error(...) ** 0.5`): recognised as its
  own quantity, but RMSE has no ExtremeXP type → dropped by criterion 4. (A derived
  quantity that *is* one of the 5 types would be kept.)

---

## 2. Scope — what is NOT a reported metric

- **Untypeable metrics** (criterion 4): RMSE, MSE, MAE, R², ROC-AUC, log-loss, MAPE,
  and any other quantity with no ExtremeXP `semanticType`. In scope for a general
  metric extractor, but OUT of scope here because ExtremeXP can't use them.
- **Non-scalar diagnostics:** `confusion_matrix`, `classification_report`,
  `multilabel_confusion_matrix`. No single bindable value (criterion 3). A typed
  metric that appears *only* inside such a bundle (e.g. F1 inside
  `classification_report`) is **not** separately reported — do not invent a row (§7.2).
- **Config/settings named "metric":** a LightGBM `"metric": {"l2","l1"}` in a params
  dict, an XGBoost `eval_metric="logloss"` — these *configure training*, not a
  computed result.
- **Predictions and probabilities:** `.predict(...)`, `.predict_proba(...)`.
- **Per-step training loss** emitted *during* the optimisation loop (per-epoch
  train/val loss inside the training loop) — training monitoring, not post-training
  evaluation.
- **Plots / figures.**

---

## 3. The ExtremeXP grammar for a metric (what a label must fit)

ExtremeXP: `define metric NAME { semanticType T; kind K; type ID; }`
- **semanticType** — for THIS project, REQUIRED and EXACTLY one of the closed
  5-value enum (§3.1). (The grammar itself allows it to be omitted, but we only
  extract metrics that have a type — see §1 criterion 4 — so every extracted metric
  carries one.)
- **kind** — REQUIRED: `single-value` or `series`.
- **type** — REQUIRED datatype; for us always `float`, set by code, **not**
  hand-labeled (so the GT schema omits it).

### 3.1 The semanticType enum (closed — these 5 are the ENTIRE in-scope set)
| semanticType | covers | examples |
|---|---|---|
| `ML_Accuracy` | accuracy family | accuracy, balanced accuracy, top-k accuracy; hand-written `correct/total` |
| `ML_Precision` | precision | `precision_score`, hand-written `tp/(tp+fp)` |
| `ML_Recall` | recall / sensitivity | `recall_score`, `tp/(tp+fn)` |
| `ML_F1Score` | F1 | `f1_score` |
| `Model_TrainingTime` | training wall-clock time | `time.time()` around `.fit()` |

Anything that would otherwise be `null` (RMSE/MSE/MAE/R²/ROC-AUC/log-loss/MAPE) is
**not extracted** (§1 criterion 4, §2). `semantic_type` is therefore never `null`
in the GT — every row is one of the 5.

### 3.2 kind
- `single-value` — a final scalar (the usual case).
- `series` — a value per fold/epoch kept as a sequence. A single mean over folds is
  `single-value`.

---

## 4. Decision procedure (per candidate on a model_evaluation line)

1. Is it a **prediction/probability** or a **plot**? → exclude.
2. Is it a **config setting** named like a metric (`eval_metric=`, `"metric":`)? →
   exclude (training config, §2).
3. Is it **non-scalar** (`confusion_matrix`, `classification_report`)? → exclude.
4. Is it a **per-step training-loop loss**? → exclude (§2).
5. **Does it map to one of the 5 ExtremeXP `semanticType` values (§3.1)?** If NO
   (RMSE/MAE/R²/AUC/log-loss/…) → **exclude** (criterion 4 — out of scope here).
6. Otherwise it is an in-scope reported metric → **include.** Record:
   - `name` = the variable it's bound to, else a short label.
   - `metric_fn` = the callee, or the expression for derived/hand-written.
   - `semantic_type` = exactly one of the 5 enum values (§3.1) — never `null`.
   - `kind` = `single-value` | `series` (§3.2).
   - `lineno` = where it is COMPUTED (inside the wrapper, if wrapped — §7.1).

GT record shape (locked, parallels the hyperparameter schema):
`name | metric_fn | semantic_type | kind | lineno`.

---

## 5. Worked examples (from the 8-script set)

### INCLUDE (maps to one of the 5 types)
| Code | name | semantic_type | why |
|---|---|---|---|
| `acc = accuracy_score(y_test, y_pred)` | acc | ML_Accuracy | named accuracy |
| `precision_score(...)` / `recall_score(...)` | precision / recall | ML_Precision / ML_Recall | named |
| `f1_score(...)` | f1 | ML_F1Score | named |
| `correct / total` | acc | ML_Accuracy | hand-written accuracy |
| `t = time.time() - start` around `.fit()` | train_time | Model_TrainingTime | wall-clock |

### EXCLUDE
| Code | why excluded |
|---|---|
| `rmse = mean_squared_error(...) ** 0.5` | no ExtremeXP type (criterion 4) — out of scope |
| `mae = mean_absolute_error(...)`, `r2 = r2_score(...)` | no ExtremeXP type (criterion 4) |
| `roc_auc_score(...)`, `log_loss(...)` | no ExtremeXP type (criterion 4) |
| `confusion_matrix(y_test, y_pred)` | non-scalar diagnostic (criterion 3) |
| `classification_report(y_test, y_pred)` | multi-metric text bundle; F1 inside it is NOT a separate row |
| `"metric": {"l2","l1"}` (LightGBM params) | training config, not a computed result |
| `preds = model.predict(X_test)` | prediction, not an assessment |

> Consequence for the corpus: the regression scripts (t1_03, t1_05, t1_06, t2_10)
> report only untypeable metrics (RMSE/MAE/R²), so each yields `metrics: []`. That is
> the correct in-scope result, not a gap — ExtremeXP has no type for those.

---

## 6. Relationship to other outputs / to DSL emission

- A metric is never a hyperparameter and vice-versa (`eval_metric` is config;
  `objective` is a task declaration — see `HYPERPARAMETER_RULES`).
- Because scope is tied to the 5 types, identification already yields exactly what
  emission needs: every entry in `metrics[]` becomes a `define metric` in `task.xxp`
  with its `semanticType`. No post-filter at emission.

---

## 7. Settled calls

1. **Metric computed inside an in-file wrapper → lineno = the computation site
   inside the wrapper, not the call/print site. [DECIDED]** (A typed metric computed
   inside `train_and_evaluate` → label the inner computation line.) The computation
   is the metric's real location, and it matches the extractor's convention so GT
   and prediction linenos align.
2. **A typed metric that appears ONLY inside an excluded non-scalar bundle is not a
   separate row. [DECIDED]** (t1_10: F1 exists only inside `classification_report`
   → no F1 row.) It was never computed as a standalone bindable scalar.
3. **Train-set scores reported post-fit count (if typed). [DECIDED]** A typed metric
   computed on the training split and surfaced is in scope — it assesses the fitted
   model and is not a during-loop training loss. (Moot in the current corpus: the
   only train-set scores are t2_10's R², which is untyped → excluded by criterion 4.)
4. **Dedup: list a typed metric once per distinct (model × data-split) computation;
   lineno disambiguates. [DECIDED]** "List once" applies only to *redundant*
   recomputation of the identical thing; genuinely different measurements are
   separate rows.

---

## 8. References
- ExtremeXP workflow/task grammar — the binding source for the 5-value
  `semanticType` enum, `kind`, and the `define metric` shape (see the project's
  ExtremeXP grammar notes). Scope here is deliberately tied to this enum.
- `sklearn.metrics` semantics — operational basis for what each named call computes.
- Companion: `HYPERPARAMETER_RULES.md` (inputs side; shared facts-vs-meaning split).
