# V3 architecture benchmark

**Measured outcome:** native-categorical XGBoost raises overall validation AP by
0.007140 to 0.256673, but lowers ROC-AUC and P@10. The entity-embedding network
substantially improves on the earlier V3 MLP-A yet remains below CatBoost. The
compact Transformer does not transfer its inner-fold advantage to main validation.
None improves unseen-resource-1 AP over CatBoost. No model was replaced.

Configuration selection used original training cases only; frozen main validation is historically reused and is not independent confirmation.

All models use the same 27 V3 features and frozen 53,408 training / 42,532 validation cases. No held-out labels, retrospective features, target changes, LightGBM fits or deployment edits.

## Training-only selection

Three reused label-mature March inner windows, with 3,162/6,403/10,367 fit cases and 4,144/3,860/2,652 evaluation cases. Fit labels mature strictly before each evaluation start; original group IDs do not cross fit/evaluation. Eval windows are disjoint. Almost all original training cases start in January, limiting both fit size and temporal coverage.

| Configuration | Mean inner AP | Fold AP SD | Mean inner P@10 | Best epochs per fold |
|---|---:|---:|---:|---|
| xgb_depth4 | 0.12561 | 0.04228 | 0.12775 | fixed trees/fixed trees/fixed trees |
| xgb_depth6 | 0.11602 | 0.03515 | 0.12364 | fixed trees/fixed trees/fixed trees |
| xgb_depth4_sqrt | 0.14421 | 0.06243 | 0.13766 | fixed trees/fixed trees/fixed trees |
| entity_sqrt | 0.14622 | 0.06169 | 0.13921 | 21/3/5 |
| entity_unweighted | 0.14935 | 0.07550 | 0.13187 | 4/5/5 |
| ft_compact | 0.16086 | 0.06153 | 0.14042 | 16/7/13 |

The six fixed settings comprise three native-categorical XGBoost configurations, two entity-network loss-weight settings, and one compact FT-style configuration. AP is sklearn average_precision_score. Neural inner early stopping restores the best weights; final epochs are the rounded median best inner epoch. Final refits use all original training cases and no outer early stopping. There is no random validation split; minibatch shuffling occurs only inside fit rows.

## Frozen validation comparison

| Model | AP | ROC-AUC | P@5 | P@10 | R@10 | F1 at 0.5 | Fit seconds* |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3 CatBoost (saved baseline) | 0.24953 | 0.76040 | 0.25670 | 0.17466 | 0.41601 | 0.19993 | 19.4 |
| xgb_depth4_sqrt | 0.25667 | 0.72871 | 0.25247 | 0.16714 | 0.39810 | 0.29207 | 1.1 |
| entity_unweighted | 0.23183 | 0.74443 | 0.23930 | 0.15797 | 0.37626 | 0.25553 | 1.2 |
| ft_compact | 0.17326 | 0.73160 | 0.19182 | 0.15421 | 0.36730 | 0.20533 | 27.5 |

*Final fit times include preprocessing; CatBoost's value is historical and not a controlled timing comparison. Top-k uses ceil(fraction × cohort size) with stable descending scores. F1 uses an evaluation convention of 0.5, not a validated risk threshold. Scores are uncalibrated.

| Model | Seen resource-1 AP | Unseen resource-1 AP | Seen P@10 | Unseen P@10 |
|---|---:|---:|---:|---:|
| V3 CatBoost | 0.25680 | 0.07407 | 0.18160 | 0.06649 |
| xgb_depth4_sqrt | 0.26797 | 0.06108 | 0.17531 | 0.08245 |
| entity_unweighted | 0.24427 | 0.06320 | 0.16326 | 0.07979 |
| ft_compact | 0.19385 | 0.06097 | 0.16012 | 0.07713 |

Seen/unseen identity membership is always relative to raw original training identities, not transformed tokens. Missing/blank/NONE is separate. Group counts, positives, prevalence, lift and instability flags are in JSON; top-k is recomputed within each group.

## Architecture and preprocessing

XGBoost uses hist/native categorical partitions, observed training-only vocabularies and unseen=>native missing. Legitimate empty strings and literal NONE remain categories. The search contrasts depth 4/6 and unit/square-root class weighting. No one-hot explosion or leaked target encoding. [Native categorical documentation](https://xgboost.readthedocs.io/en/stable/tutorials/categorical.html).

The entity network learns per-column embeddings (width min(16, ceil(sqrt(cardinality))), minimum 2), concatenated with 20 standardized numeric features. Backbone: 128/64 GELU units, LayerNorm and dropout 0.2; AdamW (lr 0.001, weight decay 0.001), gradient clipping. It differs from the earlier scikit-learn one-hot single-layer MLP in representation, architecture, optimizer, regularization, and explicit temporal early stopping.

The compact FT-style model uses one pre-norm Transformer block, token width 16, two attention heads, FFN width 64, learned numeric/categorical feature tokens and CLS pooling; AdamW lr 0.0005, weight decay 0.01, dropout 0.15. It is a modest FT-inspired implementation, not an exact reference-paper reproduction or pretrained model. No additional Transformer package or pretrained download.

Both neural encoders fit vocabularies and numeric medians/means/std only on fit rows. Signed log1p handles two recorded amounts and three time features, including negative amounts; standardized values have a fixed [-10,10] bound. UNK index 0 and actual-null index 1 are distinct from empty strings; 5% training-only categorical dropout trains the unknown embeddings. Loss weighting is either unit or sqrt(negative/positive), derived from fit labels only. Training histories record loss/AP and early-stop/budget status; final fixed epochs are not proof of convergence.

## Reproduction and limits

Python 3.12, requirements-benchmark-v3.txt. Run python -B -m src.models.benchmark_architectures_v3 --stage inner, then --stage final. Selection is written before any main validation rows are loaded. All chosen final models are fit before outer access; cached hashes prevent repeating completed fits/evaluations on recovery. Details, exact configurations, seeds, input/ID/code hashes, histories and deltas are in plan/selection/results JSON. New artifacts and per-case predictions are in data/processed/v3_architecture_benchmark/ (Git-ignored).

Single seed, small January fit sets and March inner windows limit transfer. Frozen outer validation contains June–August, with no September/October cohort under existing maturity rules. No result establishes post-shift generalization. Validation has been repeatedly reused and the historical test was previously inspected; neither is fresh independent confirmation. No outer-based configuration changes, artifact replacement, dashboard changes, commits or pushes.

## Architecture assessment and exact differences

| Architecture | Delta AP vs CatBoost | Delta ROC-AUC | Delta P@10 | Delta R@10 | Delta F1 at 0.5 |
|---|---:|---:|---:|---:|---:|
| XGBoost | +0.007140 | -0.031690 | -0.007522 | -0.017917 | +0.092132 |
| Entity embeddings | -0.017705 | -0.015971 | -0.016690 | -0.039754 | +0.055593 |
| Compact FT-style | -0.076269 | -0.028801 | -0.020451 | -0.048712 | +0.005396 |

**XGBoost:** the selected setting has depth 4, 500 trees, learning rate 0.04,
L2=10, minimum child weight 5, subsample 0.8, column sampling 0.9, and square-root
imbalance weighting (4.223600). It is the AP leader in this benchmark, not an
across-metric or robustness winner. Seen-resource-1 AP increases by 0.011171,
while unseen AP decreases by 0.012991. Its higher fixed-threshold F1 does not
establish improved ranking, calibration or a validated decision threshold.

**Entity embeddings:** unweighted BCE won over square-root weighting using
training-only AP. Best inner epochs were 4/5/5; refitting used 5 full-data epochs.
Validation AP 0.231828 exceeds the saved V3 MLP-A result 0.164686 by **0.067142**,
but remains 0.017705 below CatBoost. Seen/unseen AP is 0.244274/0.063201. Learned
embeddings plus the regularized multilayer backbone are a useful neural baseline,
without evidence of better unseen-identity generalization.

**Compact Transformer:** best inner epochs were 16/7/13; final refitting used
13 epochs. Mean inner AP 0.160856 exceeded both selected alternative families,
but outer AP fell to 0.173265, 0.076269 below CatBoost. Seen/unseen AP is
0.193850/0.060967. This is evidence against this particular modest architecture
and training budget as a replacement, not proof that all tabular Transformers
are unsuitable. The large inner/outer change warns against scaling it up based
on the already reused outer set.

All nine neural inner fits reached the early-stopping plateau before their caps;
none exhausted 80 entity or 50 Transformer epochs. This is convergence of the
monitored inner AP criterion, not proof of global optimization convergence. Final
refits deliberately used fixed epoch budgets and no outer stopping signal.
Final training BCE decreased from 0.199542 to 0.157158 for the entity model and
from 0.589966 to 0.448577 for the square-root-weighted Transformer. These losses
have different weighting and should not be compared directly across models.
Complete epoch histories, including periodic training AP and inner AP, are saved
to expose overfitting rather than hiding it behind best-epoch metrics.

Overfitting was visible: the unweighted entity model's first fold reached training
AP 0.4088 versus inner AP 0.0804 at epoch 10, after its selected epoch 4. The
Transformer's second fold reached training AP 0.2316 versus inner AP 0.0717 at
epoch 15, after its selected epoch 7. Best-weight restoration prevented using
these later checkpoints. The final entity and Transformer models have 24,369 and
12,289 trainable parameters respectively; these are deliberately compact models.

## Most promising next improvement

The next focused experiment should be a **training-only out-of-fold
CatBoost–XGBoost blend**, with blending weights selected on the existing temporal
inner folds and both AP/P@10 and unseen-resource behavior reported. CatBoost
retains the stronger broad ranking and unseen-resource AP, while XGBoost offers
a small overall AP gain and a different ranking. Complementarity is a hypothesis,
not a demonstrated ensemble improvement: no blend was fitted or selected on main
validation in this benchmark. This is more directly supported by these measurements
than a larger Transformer search. Keep the entity network as the stronger neural
reference, and require independent label-mature temporal data before making a
generalization claim about any selected improvement.

## Runtime setup and verification

The experiment used an isolated Python 3.12.16 environment, PyTorch 2.15.0 and
XGBoost 3.4.1 on CPU with two threads. Only CPU-compatible macOS wheels and small
runtime dependencies were installed; there were no CUDA or pretrained downloads.
The existing experiment runtime was reused read-only through a separate venv;
its installed packages were not changed. Exact package versions are saved in
`data/processed/v3_architecture_benchmark/environment_freeze.txt`.

On this Mac, XGBoost initially lacked an OpenMP runtime. PyTorch already supplies
`torch/lib/libomp.dylib`; exposing that directory at process launch resolved the
import without a Homebrew/system install. For a fresh Python 3.12 environment:

```sh
python3.12 -m venv /path/to/benchmark-env
/path/to/benchmark-env/bin/python -m pip install -r requirements-benchmark-v3.txt
# macOS only, if libomp is otherwise unavailable:
export DYLD_LIBRARY_PATH=/path/to/benchmark-env/lib/python3.12/site-packages/torch/lib
/path/to/benchmark-env/bin/python -B -m src.models.benchmark_architectures_v3 --stage inner
/path/to/benchmark-env/bin/python -B -m src.models.benchmark_architectures_v3 --stage final
```

Run from the repository root. Completed selection/results files are never
overwritten; use a fresh checkout/output directory for a new independent run.
No main-validation configuration changes or reruns were made after seeing scores.

Final verification passed: **172 tests, four existing warnings** (legacy V1
pandas deprecations and small-fixture scikit-learn MLP batch-size clipping).
All 18 inner APs and the three outer AP/ROC-AUC/F1/top-k measurements were
independently recomputed from saved scores. Frozen IDs, labels, ordering and
timestamps matched; input/model hashes and Aslı's private handoff were unchanged.
Selection preceded every final fit, and all three final fits completed before
outer prediction. See `v3_architecture_benchmark_verification.json` for checks and
artifact/runtime hashes. Nothing was staged, committed, pushed or uploaded.
