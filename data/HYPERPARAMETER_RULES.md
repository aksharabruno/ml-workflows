# What Is a Training Hyperparameter — Extraction Spec (DRAFT)

## 1. Definition

A **training hyperparameter** is a value that is:

1. **Predefined, not learned.** Set by the author before/around training — *not*
   a parameter learned from data during `fit` (weights, coefficients, fitted
   thresholds are **not** hyperparameters).
2. **Shapes model structure or learning dynamics.** It controls the model's
   architecture or how training proceeds (e.g. learning rate, number of
   estimators, tree depth, regularization strength).
3. **Author-chosen / plausibly tunable.** Something one would reasonably sweep in
   an experiment to improve performance.

*Grounding:* this follows the AutoML tertiary study's HPO definition —
hyperparameters are "predefined and shape aspects like model architecture and
learning dynamics," and unlike model parameters are not learned during training
(Rajenthiram, Delporte & Lago, 2025, ECSA/SADIS, LNCS 15982, p.320). *Which*
knobs are worth tuning per model is grounded in Probst et al. 2019 (Tunability)
and Bischl et al. 2023 (HPO survey).

All three criteria must hold. A value that fails any one is **not** a training
hyperparameter for our purposes.

---

## 2. Scope

**2.1 Stage scope — model_generation only.** Extract hyperparameters **only from
lines our pipeline labels `model_generation`.** Justification: in the AutoML
taxonomy, Hyperparameter Optimization sits *inside* the Model Generation phase
(Search Space = Algorithm Selection + HPO → CASH) — Rajenthiram et al. 2025,
Fig. 2, p.319. ExtremeXP experiments optimize *training* hyperparameters, so
data-preparation/split knobs are out of scope (see §5).

**2.2 Model scope — classical ML only (for now).** Supported: scikit-learn,
XGBoost, LightGBM, CatBoost and similar classical estimators. **Neural networks
(Keras/PyTorch/Transformers) are OUT OF SCOPE** in this phase — their training
loops express hyperparameters too variably to extract reliably yet.

---

## 3. Types (→ ExtremeXP `define param`)

Search-space hyperparameters are **categorical or numerical, and may have
conditional/hierarchical dependencies** (Rajenthiram et al. 2025, p.321). What a
param can *be* is fixed by the grammar: `define param NAME { type ID; default
(FLOAT|INT|STRING); <domain> }` where `<domain>` is a `range(...)` or `enum(...)`.

| Shape | Example in code | ExtremeXP domain |
|---|---|---|
| **Numeric sweep** (continuous/stepped interval) | `C=0.5`, `learning_rate=0.02`, `max_depth=8` | `range(min,max[,step])` — all-int **or** all-float |
| **Numeric choice set** (discrete options) | `n_neighbors ∈ {3,5,10}` | `enum(3,5,10)` or `enum(3.0,...)` |
| **Categorical (string)** | `penalty="l2"`, `kernel="rbf"`, `solver="lbfgs"` | `enum("l2","l1")` |

### 3.1 Hard constraints from the grammar (these decide what can even BE a param)

1. **`default` is mandatory and must be a resolvable literal** (`FLOAT|INT|STRING`).
   → A candidate whose value we **cannot resolve to a literal** has no valid
   `default` and therefore **cannot be emitted as a param.** This makes literal
   resolution of `reference`/`attribute` values a **requirement, not optional**
   (see §4). Unresolvable → flag, don't emit.
2. **No boolean type.** `default` is only float/int/string — there is no `BOOL`.
   Boolean knobs (`bootstrap=True`, `shuffle=False`) must be encoded as
   `enum("True","False")` or `enum(0,1)`. (Known awkwardness.)
3. **No object/call default.** There is no way to write `default = Adam()` or
   `default = LogisticRegression()`. So a **call-valued** candidate can only be a
   param if it is reduced to a **string label inside an `enum`** (e.g. an optimizer
   choice → `enum("adam","sgd")`). A lone, unvaried call (`optimizer=Adam()`,
   `model=LogisticRegression()`) is **not** a param — it has no literal form. This
   settles the "is a `call` candidate a param?" question at the grammar level:
   **no, unless reduced to string choices.**
4. **`range` is homogeneous** (all-int or all-float, 2 or 3 values); **`enum` is
   one type** throughout (all int, all float, or all string).

**Conditional/hierarchical dependencies** (e.g. `l1_ratio` only matters when
`penalty="elasticnet"`) — the grammar can't express these — **note as a
limitation**, don't attempt to encode for now.

**Fixed single value → keep as a constant, NOT a `define param`.** (DECIDED.)
Extraction stays faithful to the script: a `define param` with a real multi-value
domain is emitted **only when the script itself sweeps** the value (loop /
`GridSearchCV`/`RandomizedSearchCV` param grid / argparse choices). A knob the
script leaves at one literal is recorded as a hardcoded task constant (or a
concrete `param x = v` binding in the workflow), with no invented domain.
*Rationale:* suggesting what values a fixed knob *could* be swept over is the job
of Keerthiga's optimization-value recommender — **out of scope for StageLift
extraction.** We extract what's there; the recommender proposes what could be.

---

## 4. Decision procedure (per candidate)

For each AST candidate on a `model_generation` line:

1. Is it on a model_generation line? If no → **exclude** (out of scope).
2. Is the value **learned from data** (a fit result, a `.shape`-derived count)?
   If yes → **exclude** (fails criterion 1).
3. Is it the **model/estimator object itself** (`model = LogisticRegression()`)?
   If yes → **exclude** — it's recorded in `models`, not a hyperparameter.
   Its *configuration arguments* are separate candidates and follow these rules.
4. Is it a **task declaration** — an argument whose *value* changes which ML
   problem the model solves (classification ↔ regression ↔ ranking), not how well
   it solves it? The canonical case is `objective` (LightGBM alias `application`):
   `XGBClassifier(objective="binary:logistic")` is a classifier,
   `objective="reg:squarederror"` a regressor; `LGBMModel(objective="regression")`
   vs `"binary"` is a different task. If yes → **exclude** — it defines the
   `ml_problem`, it is not a knob tuned *within* a fixed problem. (This is narrow:
   it does NOT catch categorical knobs that keep the task fixed, e.g.
   `solver="lbfgs"`, `criterion="gini"`, `loss="hinge"` — those remain ordinary
   categorical candidates per §7 item 4.)
5. Does it **shape model structure or learning dynamics** and is it plausibly
   tunable? If yes → **include**; else → **exclude**.
6. Classify the included value as **numerical** or **categorical** (§3).

**Two separate levels — don't conflate them:**
- **Identification** (this §4): "is this candidate a training hyperparameter?" The
  INCLUDE list below records *every* identified hyperparameter with its value,
  whether fixed or swept. This is extraction deliverable 1 (`hyperparameters[]`).
- **DSL emission** (deliverable 2): a hyperparameter the script **sweeps** →
  `define param` with its domain; a hyperparameter left at **one fixed literal** →
  hardcoded constant, no `define param` (see §3, DECIDED). So a value can be a
  *bona fide hyperparameter* in extraction yet appear as a *constant* in the DSL.

Value resolution (`resolution` field):
- `literal` → ready to use as `default`.
- `reference`/`attribute` (`BATCH_SIZE`, `Config.LR`) → **genuine hyperparameters**,
  but the literal **must** be resolved from where the name is defined (the grammar
  requires a literal `default`, §3.1 #1). If it cannot be resolved → flag, don't emit.
- `call` (`Adam()`, `LogisticRegression()`) → **not a param** unless it's an
  actually-varied choice reducible to string labels in an `enum` (§3.1 #3).
  A single unvaried call is model/implementation identity, not a param.

**Line numbers (`lineno`) — anchor on the call's START. [DECIDED]** A knob's
`lineno` is the line where its model's constructor/call *begins*, not the line the
individual value sits on. For a multi-line call, every knob shares the opening
line:
```
48: log_model = LogisticRegression(      ← max_iter AND solver both get lineno 48
49:     max_iter=5000,
50:     solver="lbfgs",
51: )
```
For a `**params` unpack, anchor on the `Model(**params)` call line (not the dict).
Rationale: `lineno` is a human/trace label, not a resolution input — the resolver
locates the value by finding the call that *spans* the line and reading the AST, so
any line in the call's range resolves identically; the start line groups a call's
knobs under one anchor and matches how the GT is hand-labeled.

---

## 5. Worked examples (from the corpus)

### INCLUDE
| Code | Hyperparameter | Type | Why |
|---|---|---|---|
| `RandomForestClassifier(n_estimators=100)` | `n_estimators` = 100 | numerical | shapes model; tunable |
| `LogisticRegression(C=0.5)` | `C` = 0.5 | numerical | regularization strength |
| `SVC(kernel="rbf")` | `kernel` = "rbf" | categorical | model structure choice |
| `XGBClassifier(learning_rate=0.1, max_depth=6)` | both | numerical | learning dynamics / structure |

### EXCLUDE
| Code | Why excluded |
|---|---|
| `model = LogisticRegression()` | the model object — recorded in `models`, not a hyperparameter (criterion 3) |
| `XGBClassifier(objective="binary:logistic")`, `LGBMModel(objective="regression")` | task declaration — the value *defines the ML problem* (change it and it's a different problem), so it belongs to `ml_problem`, not a tuning knob (§4 step 4, §7 item 6) |
| `test_size=0.19` (in `train_test_split`) | data-split knob, lives in data_preparation — **out of stage scope** (§2.1); not a *training* hyperparameter |
| `random_state=42` | reproducibility seed, not a tuning knob that shapes the model (and usually in splitting/data-prep) |
| `coef_`, fitted weights, `model.feature_importances_` | learned from data (criterion 1) |
| `num_classes = len(set(y))` | dictated by the data's shape, not author-chosen |
| file paths, device, dtype, logging cadence | plumbing/config, not hyperparameters |

> Note on t1_07: under this spec it yields **zero** training hyperparameters —
> `test_size` and `random_state` are out of scope, and `LogisticRegression()` is
> the model, not a hyperparameter. That is the *correct* result: t1_07 does no
> training-time tuning. (This is a scope change from the earlier output, which
> wrongly listed all three.)

---

## 6. Relationship to other outputs

- **`models`** — the model/estimator identity lives here, never in
  `hyperparameters`.
- **`metrics`** — outputs, handled separately (`model_evaluation`). A metric is
  never a hyperparameter.
- **Categorical model choice** (`model_architecture`) is a hyperparameter **only
  when the script actually varies the model** (e.g. a loop over several
  estimators). A single fixed instantiation is the task's implementation.

---

## 7. Open items to agree on (the "everyone agrees" part)

1. **Fixed-value params → keep as constant. [DECIDED]** Only values the script
   actually sweeps become `define param`s; a fixed literal stays a constant.
   Suggesting sweep values for a fixed knob is Keerthiga's optimization-value
   recommender's job, **out of scope** here (see §3, §4).
2. **`random_state` / seeds → exclude. [DECIDED]** Fails criterion 2 (shapes
   nothing; reproducibility only), not a tuning knob.
3. **Conditional dependencies → document-only. [DECIDED]** The grammar can't
   express them and it isn't ours to extend; note as a limitation, don't encode.
4. **optimizer/loss/scheduler objects → not a special case. [DECIDED]** These are
   neural-network constructs, and NNs are out of scope (§2.2). Their classical-ML
   analogs are string kwargs (`solver="lbfgs"`, `criterion="gini"`, `loss="hinge"`)
   → ordinary categorical candidates, handled by the normal rules.
5. **Boolean encoding (only when a boolean is *swept*) → `enum("True","False")`.
   [DECIDED]** Readable, matches Python's `str(bool)`; task.py converts via
   `v == "True"`. (No BOOL type exists — §3.1 #2. A fixed boolean is a constant,
   per item 1.)
6. **`objective` (and problem-defining args generally) → exclude. [DECIDED,
   2026-12-14, advisor]** An argument whose value changes *which ML problem* the
   model solves is a task declaration, not a hyperparameter: a different value makes
   it a different script (regression vs classification), so it belongs to
   `ml_problem`. This is narrow — it does not override item 4; categorical knobs
   that keep the task fixed (`solver`, `criterion`, `loss="hinge"`) stay ordinary
   candidates. Affects the corpus: `objective` must leave the GT for the XGBoost and
   LightGBM scripts (t1_02, t1_03).


---

## 8. References
- Rajenthiram, K., Delporte, P., Lago, P. (2025). *AutoML: A Tertiary Study of
  Phases, Methods, Tools, and Frameworks.* ECSA 2025 Workshops (SADIS),
  LNCS 15982, pp. 313–328. — definition, taxonomy, categorical/numerical split.
- Probst, P., Boulesteix, A.-L., Bischl, B. (2019). *Tunability.* JMLR 20(53). —
  which hyperparameters are worth tuning per algorithm.
- Bischl, B., et al. (2023). *Hyperparameter Optimization: Foundations…* WIREs /
  arXiv:2107.05847. — per-learner search spaces.
