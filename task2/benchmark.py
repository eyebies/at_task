import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix
)
from sklearn.model_selection import StratifiedKFold


# ============================================================
# CONFIGURATION
# ============================================================

CSV_PATH = "../bfw-datatable.csv"

FEATURE_ROOT = "bfw_facenet_features"

OUTPUT_ROOT = "bfw_facenet_2fold_accuracy_threshold"

os.makedirs(OUTPUT_ROOT, exist_ok=True)

RANDOM_SEED = 42

N_FOLDS = 2

# Number of candidate thresholds.
# This is NOT a fixed threshold value.
N_THRESHOLDS = 5000


# ============================================================
# SUBGROUP DEFINITIONS
# ============================================================

BF_ATT1 = "black_females"
BF_ATT2 = "black_females"

WF_ATT1 = "white_females"
WF_ATT2 = "white_females"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 80)
print("BFW FACENET — 2-FOLD ACCURACY-OPTIMIZED THRESHOLD EXPERIMENT")
print("=" * 80)

df = pd.read_csv(CSV_PATH)

print("\nTotal pairs:", len(df))


# ============================================================
# FIND LABEL COLUMN
# ============================================================

possible_label_columns = [
    "label",
    "target",
    "same",
    "is_same",
    "verification",
    "match"
]

label_col = None

for col in possible_label_columns:

    if col in df.columns:

        label_col = col
        break


if label_col is None:

    raise ValueError(
        "Could not find label column. "
        f"Available columns: {list(df.columns)}"
    )


print("Label column:", label_col)


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def normalize_label(x):

    if isinstance(x, str):

        value = x.lower().strip()

        if value in [
            "1",
            "true",
            "genuine",
            "same",
            "match"
        ]:
            return 1

        if value in [
            "0",
            "false",
            "impostor",
            "different",
            "nonmatch",
            "non-match"
        ]:
            return 0

    return int(x)


df["label"] = df[label_col].apply(normalize_label)


# ============================================================
# SELECT BF / WF PAIRS
# ============================================================

bf_pairs = df[
    (df["att1"] == BF_ATT1) &
    (df["att2"] == BF_ATT2)
].copy()

wf_pairs = df[
    (df["att1"] == WF_ATT1) &
    (df["att2"] == WF_ATT2)
].copy()


print("\nPairs:")
print("BF:", len(bf_pairs))
print("WF:", len(wf_pairs))


# ============================================================
# FEATURE PATH
# ============================================================

def get_feature_path(group, image_path):

    base = os.path.splitext(image_path)[0]

    return os.path.join(
        FEATURE_ROOT,
        group,
        base + ".npy"
    )


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(f1, f2):

    f1 = np.asarray(
        f1,
        dtype=np.float32
    )

    f2 = np.asarray(
        f2,
        dtype=np.float32
    )

    n1 = np.linalg.norm(f1)
    n2 = np.linalg.norm(f2)

    if n1 == 0 or n2 == 0:

        return np.nan

    return float(
        np.dot(f1, f2)
        /
        (n1 * n2)
    )


# ============================================================
# COMPUTE SCORES
# ============================================================

def compute_scores(pairs, group):

    results = []

    missing = []

    for idx, row in pairs.iterrows():

        p1 = row["p1"]
        p2 = row["p2"]

        f1_path = get_feature_path(
            group,
            p1
        )

        f2_path = get_feature_path(
            group,
            p2
        )

        if not os.path.exists(f1_path):

            missing.append({
                "index": idx,
                "group": group,
                "image": p1,
                "reason": "feature_1_missing"
            })

            continue

        if not os.path.exists(f2_path):

            missing.append({
                "index": idx,
                "group": group,
                "image": p2,
                "reason": "feature_2_missing"
            })

            continue

        try:

            f1 = np.load(f1_path)
            f2 = np.load(f2_path)

            score = cosine_similarity(
                f1,
                f2
            )

            if np.isnan(score):

                missing.append({
                    "index": idx,
                    "group": group,
                    "image": "",
                    "reason": "invalid_embedding"
                })

                continue

            results.append({
                "index": idx,
                "p1": p1,
                "p2": p2,
                "label": int(row["label"]),
                "score": score,
                "subgroup": group
            })

        except Exception as e:

            missing.append({
                "index": idx,
                "group": group,
                "image": p1,
                "reason": str(e)
            })

    return (
        pd.DataFrame(results),
        pd.DataFrame(missing)
    )


# ============================================================
# COMPUTE BF SCORES
# ============================================================

print("\n" + "=" * 80)
print("COMPUTING BF COSINE SCORES")
print("=" * 80)

bf_scores, bf_missing = compute_scores(
    bf_pairs,
    "BF"
)


# ============================================================
# COMPUTE WF SCORES
# ============================================================

print("\n" + "=" * 80)
print("COMPUTING WF COSINE SCORES")
print("=" * 80)

wf_scores, wf_missing = compute_scores(
    wf_pairs,
    "WF"
)


# ============================================================
# COMBINE
# ============================================================

scores = pd.concat(
    [
        bf_scores,
        wf_scores
    ],
    ignore_index=True
)


scores.to_csv(
    os.path.join(
        OUTPUT_ROOT,
        "all_pair_scores.csv"
    ),
    index=False
)


print("\nComputed:")
print("BF:", len(bf_scores))
print("WF:", len(wf_scores))

print("\nMissing:")
print("BF:", len(bf_missing))
print("WF:", len(wf_missing))


# ============================================================
# BASIC SCORE SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("SCORE SUMMARY")
print("=" * 80)

for group in ["BF", "WF"]:

    d = scores[
        scores["subgroup"] == group
    ]

    print(f"\n{group}")

    print(
        "Pairs:",
        len(d)
    )

    print(
        "Genuine:",
        int((d["label"] == 1).sum())
    )

    print(
        "Impostor:",
        int((d["label"] == 0).sum())
    )


# ============================================================
# THRESHOLD CANDIDATES
# ============================================================

def make_thresholds(data, n=N_THRESHOLDS):

    score_min = data["score"].min()
    score_max = data["score"].max()

    return np.linspace(
        score_min,
        score_max,
        n
    )


# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(
    data,
    threshold
):

    y_true = data["label"].to_numpy()

    similarity = data["score"].to_numpy()

    predictions = (
        similarity >= threshold
    ).astype(int)

    genuine = (
        y_true == 1
    )

    impostor = (
        y_true == 0
    )

    n_genuine = int(
        genuine.sum()
    )

    n_impostor = int(
        impostor.sum()
    )

    # --------------------------------------------------------
    # TAR
    # --------------------------------------------------------

    if n_genuine > 0:

        tar = np.mean(
            predictions[genuine] == 1
        )

    else:

        tar = np.nan


    # --------------------------------------------------------
    # FAR
    # --------------------------------------------------------

    if n_impostor > 0:

        far = np.mean(
            predictions[impostor] == 1
        )

    else:

        far = np.nan


    # --------------------------------------------------------
    # FRR
    # --------------------------------------------------------

    frr = 1.0 - tar


    # --------------------------------------------------------
    # TNR
    # --------------------------------------------------------

    tnr = 1.0 - far


    # --------------------------------------------------------
    # ACCURACY
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        predictions
    )


    # --------------------------------------------------------
    # BALANCED ACCURACY
    # --------------------------------------------------------

    balanced_accuracy = (
        tar + tnr
    ) / 2.0


    # --------------------------------------------------------
    # PRECISION
    # --------------------------------------------------------

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )


    # --------------------------------------------------------
    # F1
    # --------------------------------------------------------

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )


    # --------------------------------------------------------
    # AUC
    #
    # AUC does not depend on threshold.
    # --------------------------------------------------------

    try:

        auc = roc_auc_score(
            y_true,
            similarity
        )

    except Exception:

        auc = np.nan


    return {
        "threshold": float(threshold),
        "TAR": float(tar),
        "FAR": float(far),
        "FRR": float(frr),
        "TNR": float(tnr),
        "Accuracy": float(accuracy),
        "Balanced_Accuracy": float(
            balanced_accuracy
        ),
        "Precision": float(precision),
        "F1": float(f1),
        "AUC": float(auc),
        "N_pairs": len(data),
        "N_genuine": n_genuine,
        "N_impostor": n_impostor
    }


# ============================================================
# FAIRNESS / DISPARITY
# ============================================================

def disparity(
    bf_metrics,
    wf_metrics
):

    return {
        "TAR_gap": abs(
            bf_metrics["TAR"]
            -
            wf_metrics["TAR"]
        ),

        "FAR_gap": abs(
            bf_metrics["FAR"]
            -
            wf_metrics["FAR"]
        ),

        "Accuracy_gap": abs(
            bf_metrics["Accuracy"]
            -
            wf_metrics["Accuracy"]
        ),

        "F1_gap": abs(
            bf_metrics["F1"]
            -
            wf_metrics["F1"]
        )
    }


# ============================================================
# GLOBAL THRESHOLD SELECTION
# ============================================================
#
# PRIMARY OBJECTIVE:
#
#     maximize overall development accuracy
#
# SECONDARY:
#
#     maximize mean BF/WF accuracy
#
# THIRD:
#
#     minimize BF/WF disparity
#
# This prevents fairness from being optimized at the
# expense of recognition performance.
# ============================================================

def select_global_threshold(
    development
):

    thresholds = make_thresholds(
        development
    )

    candidates = []

    bf_dev = development[
        development["subgroup"] == "BF"
    ]

    wf_dev = development[
        development["subgroup"] == "WF"
    ]

    for threshold in thresholds:

        overall = calculate_metrics(
            development,
            threshold
        )

        bf = calculate_metrics(
            bf_dev,
            threshold
        )

        wf = calculate_metrics(
            wf_dev,
            threshold
        )

        gaps = disparity(
            bf,
            wf
        )

        candidates.append({

            "threshold": threshold,

            "overall_accuracy":
                overall["Accuracy"],

            "overall_f1":
                overall["F1"],

            "overall_balanced_accuracy":
                overall["Balanced_Accuracy"],

            "mean_class_accuracy":
                (
                    bf["Accuracy"]
                    +
                    wf["Accuracy"]
                ) / 2.0,

            "mean_class_f1":
                (
                    bf["F1"]
                    +
                    wf["F1"]
                ) / 2.0,

            "TAR_gap":
                gaps["TAR_gap"],

            "FAR_gap":
                gaps["FAR_gap"],

            "Accuracy_gap":
                gaps["Accuracy_gap"],

            "F1_gap":
                gaps["F1_gap"]
        })

    candidate_df = pd.DataFrame(
        candidates
    )

    # --------------------------------------------------------
    # Lexicographic optimization
    #
    # 1. Highest overall accuracy
    # 2. Highest mean class accuracy
    # 3. Highest mean class F1
    # 4. Smallest TAR disparity
    # 5. Smallest FAR disparity
    # --------------------------------------------------------

    candidate_df = candidate_df.sort_values(
        by=[
            "overall_accuracy",
            "mean_class_accuracy",
            "mean_class_f1",
            "TAR_gap",
            "FAR_gap"
        ],
        ascending=[
            False,
            False,
            False,
            True,
            True
        ]
    )

    best = candidate_df.iloc[0]

    return (
        float(best["threshold"]),
        candidate_df
    )


# ============================================================
# CLASS-SPECIFIC THRESHOLD SELECTION
# ============================================================
#
# PRIMARY OBJECTIVE:
#
#     maximize the accuracy of THAT subgroup
#
# SECONDARY:
#
#     maximize subgroup F1
#
# THIRD:
#
#     maximize subgroup balanced accuracy
#
# FAIRNESS IS NOT THE PRIMARY OBJECTIVE.
#
# It is evaluated afterward.
# ============================================================

def select_class_threshold(
    development,
    subgroup
):

    data = development[
        development["subgroup"] == subgroup
    ].copy()

    thresholds = make_thresholds(
        data
    )

    candidates = []

    for threshold in thresholds:

        metrics = calculate_metrics(
            data,
            threshold
        )

        candidates.append({
            "threshold": threshold,
            "accuracy": metrics["Accuracy"],
            "f1": metrics["F1"],
            "balanced_accuracy":
                metrics["Balanced_Accuracy"],
            "TAR": metrics["TAR"],
            "FAR": metrics["FAR"],
            "FRR": metrics["FRR"]
        })

    candidate_df = pd.DataFrame(
        candidates
    )

    candidate_df = candidate_df.sort_values(
        by=[
            "accuracy",
            "f1",
            "balanced_accuracy"
        ],
        ascending=[
            False,
            False,
            False
        ]
    )

    best = candidate_df.iloc[0]

    return (
        float(best["threshold"]),
        candidate_df
    )


# ============================================================
# 2-FOLD CROSS VALIDATION
# ============================================================

print("\n" + "=" * 80)
print("2-FOLD CROSS-VALIDATED THRESHOLD LEARNING")
print("=" * 80)


fold_results = []

threshold_results = []


# ------------------------------------------------------------
# We split each subgroup independently.
#
# This guarantees that each fold contains BF and WF data.
# ------------------------------------------------------------

bf = scores[
    scores["subgroup"] == "BF"
].reset_index(drop=True)

wf = scores[
    scores["subgroup"] == "WF"
].reset_index(drop=True)


bf_cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=RANDOM_SEED
)

wf_cv = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=RANDOM_SEED
)


bf_splits = list(
    bf_cv.split(
        bf,
        bf["label"]
    )
)

wf_splits = list(
    wf_cv.split(
        wf,
        wf["label"]
    )
)


for fold_number in range(N_FOLDS):

    print("\n" + "-" * 80)
    print(f"FOLD {fold_number + 1}")
    print("-" * 80)

    # ========================================================
    # DEVELOPMENT / TEST
    # ========================================================

    bf_train_idx, bf_test_idx = \
        bf_splits[fold_number]

    wf_train_idx, wf_test_idx = \
        wf_splits[fold_number]


    bf_dev = bf.iloc[
        bf_train_idx
    ].reset_index(drop=True)

    bf_test = bf.iloc[
        bf_test_idx
    ].reset_index(drop=True)


    wf_dev = wf.iloc[
        wf_train_idx
    ].reset_index(drop=True)

    wf_test = wf.iloc[
        wf_test_idx
    ].reset_index(drop=True)


    development = pd.concat(
        [
            bf_dev,
            wf_dev
        ],
        ignore_index=True
    )


    test = pd.concat(
        [
            bf_test,
            wf_test
        ],
        ignore_index=True
    )


    print(
        "Development:",
        len(development)
    )

    print(
        "Test:",
        len(test)
    )


    # ========================================================
    # GLOBAL THRESHOLD
    # ========================================================

    global_threshold, global_search = \
        select_global_threshold(
            development
        )


    # ========================================================
    # BF THRESHOLD
    # ========================================================

    bf_threshold, bf_search = \
        select_class_threshold(
            development,
            "BF"
        )


    # ========================================================
    # WF THRESHOLD
    # ========================================================

    wf_threshold, wf_search = \
        select_class_threshold(
            development,
            "WF"
        )


    print(
        f"\nGlobal threshold: "
        f"{global_threshold:.6f}"
    )

    print(
        f"BF threshold:     "
        f"{bf_threshold:.6f}"
    )

    print(
        f"WF threshold:     "
        f"{wf_threshold:.6f}"
    )


    # ========================================================
    # DEVELOPMENT PERFORMANCE
    # ========================================================

    global_bf_dev = calculate_metrics(
        bf_dev,
        global_threshold
    )

    global_wf_dev = calculate_metrics(
        wf_dev,
        global_threshold
    )


    specific_bf_dev = calculate_metrics(
        bf_dev,
        bf_threshold
    )

    specific_wf_dev = calculate_metrics(
        wf_dev,
        wf_threshold
    )


    # ========================================================
    # HELD-OUT TEST
    # ========================================================

    global_overall_test = calculate_metrics(
        test,
        global_threshold
    )

    global_bf_test = calculate_metrics(
        bf_test,
        global_threshold
    )

    global_wf_test = calculate_metrics(
        wf_test,
        global_threshold
    )


    specific_bf_test = calculate_metrics(
        bf_test,
        bf_threshold
    )

    specific_wf_test = calculate_metrics(
        wf_test,
        wf_threshold
    )


    # ========================================================
    # STORE THRESHOLDS
    # ========================================================

    threshold_results.extend([

        {
            "fold": fold_number + 1,
            "scenario": "Global",
            "subgroup": "ALL",
            "threshold": global_threshold
        },

        {
            "fold": fold_number + 1,
            "scenario": "Class_Specific",
            "subgroup": "BF",
            "threshold": bf_threshold
        },

        {
            "fold": fold_number + 1,
            "scenario": "Class_Specific",
            "subgroup": "WF",
            "threshold": wf_threshold
        }
    ])


    # ========================================================
    # STORE TEST RESULTS
    # ========================================================

    test_result_list = [

        (
            "Global",
            "BF",
            global_bf_test,
            global_threshold
        ),

        (
            "Global",
            "WF",
            global_wf_test,
            global_threshold
        ),

        (
            "Class_Specific",
            "BF",
            specific_bf_test,
            bf_threshold
        ),

        (
            "Class_Specific",
            "WF",
            specific_wf_test,
            wf_threshold
        )
    ]


    for scenario, subgroup, metrics, threshold in \
            test_result_list:

        fold_results.append({

            "fold":
                fold_number + 1,

            "scenario":
                scenario,

            "subgroup":
                subgroup,

            "threshold":
                threshold,

            "TAR":
                metrics["TAR"],

            "FAR":
                metrics["FAR"],

            "FRR":
                metrics["FRR"],

            "TNR":
                metrics["TNR"],

            "Accuracy":
                metrics["Accuracy"],

            "Balanced_Accuracy":
                metrics["Balanced_Accuracy"],

            "Precision":
                metrics["Precision"],

            "F1":
                metrics["F1"],

            "AUC":
                metrics["AUC"],

            "N_pairs":
                metrics["N_pairs"],

            "N_genuine":
                metrics["N_genuine"],

            "N_impostor":
                metrics["N_impostor"]
        })


    # ========================================================
    # PRINT FOLD PERFORMANCE
    # ========================================================

    print("\nHeld-out test:")

    print(
        f"Global BF: "
        f"Acc={global_bf_test['Accuracy']:.4f}, "
        f"F1={global_bf_test['F1']:.4f}, "
        f"TAR={global_bf_test['TAR']:.4f}, "
        f"FAR={global_bf_test['FAR']:.4f}"
    )

    print(
        f"Global WF: "
        f"Acc={global_wf_test['Accuracy']:.4f}, "
        f"F1={global_wf_test['F1']:.4f}, "
        f"TAR={global_wf_test['TAR']:.4f}, "
        f"FAR={global_wf_test['FAR']:.4f}"
    )

    print(
        f"Specific BF: "
        f"Acc={specific_bf_test['Accuracy']:.4f}, "
        f"F1={specific_bf_test['F1']:.4f}, "
        f"TAR={specific_bf_test['TAR']:.4f}, "
        f"FAR={specific_bf_test['FAR']:.4f}"
    )

    print(
        f"Specific WF: "
        f"Acc={specific_wf_test['Accuracy']:.4f}, "
        f"F1={specific_wf_test['F1']:.4f}, "
        f"TAR={specific_wf_test['TAR']:.4f}, "
        f"FAR={specific_wf_test['FAR']:.4f}"
    )


# ============================================================
# SAVE FOLD RESULTS
# ============================================================

fold_results_df = pd.DataFrame(
    fold_results
)

fold_results_df.to_csv(
    os.path.join(
        OUTPUT_ROOT,
        "2fold_test_results.csv"
    ),
    index=False
)


threshold_results_df = pd.DataFrame(
    threshold_results
)

threshold_results_df.to_csv(
    os.path.join(
        OUTPUT_ROOT,
        "2fold_thresholds.csv"
    ),
    index=False
)


# ============================================================
# CROSS-VALIDATED SUMMARY
# ============================================================

summary_rows = []


for scenario in [
    "Global",
    "Class_Specific"
]:

    for subgroup in [
        "BF",
        "WF"
    ]:

        d = fold_results_df[
            (fold_results_df["scenario"] == scenario) &
            (fold_results_df["subgroup"] == subgroup)
        ]

        row = {

            "scenario":
                scenario,

            "subgroup":
                subgroup,

            "threshold_mean":
                d["threshold"].mean(),

            "threshold_std":
                d["threshold"].std(),

            "Accuracy_mean":
                d["Accuracy"].mean(),

            "Accuracy_std":
                d["Accuracy"].std(),

            "F1_mean":
                d["F1"].mean(),

            "F1_std":
                d["F1"].std(),

            "TAR_mean":
                d["TAR"].mean(),

            "TAR_std":
                d["TAR"].std(),

            "FAR_mean":
                d["FAR"].mean(),

            "FAR_std":
                d["FAR"].std(),

            "FRR_mean":
                d["FRR"].mean(),

            "FRR_std":
                d["FRR"].std(),

            "Balanced_Accuracy_mean":
                d["Balanced_Accuracy"].mean(),

            "Balanced_Accuracy_std":
                d["Balanced_Accuracy"].std(),

            "AUC_mean":
                d["AUC"].mean(),

            "AUC_std":
                d["AUC"].std()
        }

        summary_rows.append(row)


summary_df = pd.DataFrame(
    summary_rows
)


summary_df.to_csv(
    os.path.join(
        OUTPUT_ROOT,
        "cross_validated_summary.csv"
    ),
    index=False
)


# ============================================================
# OVERALL TEST PERFORMANCE
# ============================================================
#
# For each fold, we already have BF and WF results.
#
# Because each subgroup is evaluated separately, calculate
# overall performance using the actual pair counts.
# ============================================================

overall_rows = []


for fold_number in range(1, N_FOLDS + 1):

    fold_test = scores.copy()

    # --------------------------------------------------------
    # Recreate the same fold assignment
    # --------------------------------------------------------

    bf_train_idx, bf_test_idx = \
        bf_splits[fold_number - 1]

    wf_train_idx, wf_test_idx = \
        wf_splits[fold_number - 1]


    bf_test_fold = bf.iloc[
        bf_test_idx
    ].copy()

    wf_test_fold = wf.iloc[
        wf_test_idx
    ].copy()


    test_fold = pd.concat(
        [
            bf_test_fold,
            wf_test_fold
        ],
        ignore_index=True
    )


    # --------------------------------------------------------
    # Retrieve thresholds
    # --------------------------------------------------------

    fold_thresholds = threshold_results_df[
        threshold_results_df["fold"] == fold_number
    ]


    global_threshold = fold_thresholds[
        fold_thresholds["scenario"] == "Global"
    ]["threshold"].iloc[0]


    bf_threshold = fold_thresholds[
        (fold_thresholds["scenario"] == "Class_Specific") &
        (fold_thresholds["subgroup"] == "BF")
    ]["threshold"].iloc[0]


    wf_threshold = fold_thresholds[
        (fold_thresholds["scenario"] == "Class_Specific") &
        (fold_thresholds["subgroup"] == "WF")
    ]["threshold"].iloc[0]


    # --------------------------------------------------------
    # Global prediction
    # --------------------------------------------------------

    global_predictions = (
        test_fold["score"].to_numpy()
        >= global_threshold
    ).astype(int)


    global_accuracy = accuracy_score(
        test_fold["label"],
        global_predictions
    )


    global_f1 = f1_score(
        test_fold["label"],
        global_predictions,
        zero_division=0
    )


    global_balanced_accuracy = \
        balanced_accuracy_score(
            test_fold["label"],
            global_predictions
        )


    # --------------------------------------------------------
    # Class-specific prediction
    # --------------------------------------------------------

    specific_predictions = np.zeros(
        len(test_fold),
        dtype=int
    )


    bf_mask = (
        test_fold["subgroup"] == "BF"
    )

    wf_mask = (
        test_fold["subgroup"] == "WF"
    )


    specific_predictions[
        bf_mask
    ] = (
        test_fold.loc[
            bf_mask,
            "score"
        ].to_numpy()
        >= bf_threshold
    ).astype(int)


    specific_predictions[
        wf_mask
    ] = (
        test_fold.loc[
            wf_mask,
            "score"
        ].to_numpy()
        >= wf_threshold
    ).astype(int)


    specific_accuracy = accuracy_score(
        test_fold["label"],
        specific_predictions
    )


    specific_f1 = f1_score(
        test_fold["label"],
        specific_predictions,
        zero_division=0
    )


    specific_balanced_accuracy = \
        balanced_accuracy_score(
            test_fold["label"],
            specific_predictions
        )


    overall_rows.append({

        "fold":
            fold_number,

        "Global_Accuracy":
            global_accuracy,

        "Global_F1":
            global_f1,

        "Global_Balanced_Accuracy":
            global_balanced_accuracy,

        "Class_Specific_Accuracy":
            specific_accuracy,

        "Class_Specific_F1":
            specific_f1,

        "Class_Specific_Balanced_Accuracy":
            specific_balanced_accuracy
    })


overall_df = pd.DataFrame(
    overall_rows
)


overall_df.to_csv(
    os.path.join(
        OUTPUT_ROOT,
        "overall_test_performance.csv"
    ),
    index=False
)


# ============================================================
# OVERALL MEAN PERFORMANCE
# ============================================================

overall_mean = pd.DataFrame([{

    "Global_Accuracy":
        overall_df["Global_Accuracy"].mean(),

    "Class_Specific_Accuracy":
        overall_df[
            "Class_Specific_Accuracy"
        ].mean(),

    "Global_F1":
        overall_df["Global_F1"].mean(),

    "Class_Specific_F1":
        overall_df[
            "Class_Specific_F1"
        ].mean(),

    "Global_Balanced_Accuracy":
        overall_df[
            "Global_Balanced_Accuracy"
        ].mean(),

    "Class_Specific_Balanced_Accuracy":
        overall_df[
            "Class_Specific_Balanced_Accuracy"
        ].mean()
}])


overall_mean.to_csv(
    os.path.join(
        OUTPUT_ROOT,
        "overall_mean_performance.csv"
    ),
    index=False
)


# ============================================================
# BF/WF DISPARITY
# ============================================================

disparity_rows = []


for scenario in [
    "Global",
    "Class_Specific"
]:

    bf_data = fold_results_df[
        (fold_results_df["scenario"] == scenario) &
        (fold_results_df["subgroup"] == "BF")
    ]

    wf_data = fold_results_df[
        (fold_results_df["scenario"] == scenario) &
        (fold_results_df["subgroup"] == "WF")
    ]


    for metric in [
        "Accuracy",
        "F1",
        "TAR",
        "FAR",
        "Balanced_Accuracy"
    ]:

        bf_value = bf_data[
            metric
        ].mean()

        wf_value = wf_data[
            metric
        ].mean()


        disparity_rows.append({

            "scenario":
                scenario,

            "metric":
                metric,

            "BF":
                bf_value,

            "WF":
                wf_value,

            "absolute_gap":
                abs(
                    bf_value
                    -
                    wf_value
                ),

            "BF_minus_WF":
                bf_value
                -
                wf_value
        })


disparity_df = pd.DataFrame(
    disparity_rows
)


disparity_df.to_csv(
    os.path.join(
        OUTPUT_ROOT,
        "bf_wf_disparity.csv"
    ),
    index=False
)


# ============================================================
# DET PLOT
# ============================================================

print("\n" + "=" * 80)
print("CREATING DET PLOT")
print("=" * 80)


plt.figure(
    figsize=(10, 8)
)


for subgroup, color, label in [

    ("BF", "blue", "Black Female"),

    ("WF", "red", "White Female")
]:

    data = scores[
        scores["subgroup"] == subgroup
    ]

    y_true = data["label"].to_numpy()

    similarity = data["score"].to_numpy()


    fpr, tpr, thresholds = roc_curve(
        y_true,
        similarity
    )


    far = fpr

    frr = 1.0 - tpr


    plt.plot(
        far * 100,
        frr * 100,
        color=color,
        linewidth=2,
        label=label
    )


plt.xlabel(
    "False Acceptance Rate (%)",
    fontsize=13
)

plt.ylabel(
    "False Rejection Rate (%)",
    fontsize=13
)

plt.title(
    "BFW FaceNet DET Curves",
    fontsize=15,
    fontweight="bold"
)

plt.xscale("log")
plt.yscale("log")

plt.grid(
    True,
    which="both",
    linestyle="--",
    alpha=0.3
)

plt.legend()

plt.tight_layout()


plt.savefig(
    os.path.join(
        OUTPUT_ROOT,
        "DET_BF_WF.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# SCORE DISTRIBUTION
# ============================================================

plt.figure(
    figsize=(12, 7)
)


for subgroup, color in [

    ("BF", "blue"),

    ("WF", "red")
]:

    data = scores[
        scores["subgroup"] == subgroup
    ]


    genuine = data[
        data["label"] == 1
    ]["score"]


    impostor = data[
        data["label"] == 0
    ]["score"]


    plt.hist(
        genuine,
        bins=100,
        density=True,
        alpha=0.25,
        color=color,
        label=f"{subgroup} Genuine"
    )


    plt.hist(
        impostor,
        bins=100,
        density=True,
        alpha=0.25,
        color=color,
        linestyle="--",
        label=f"{subgroup} Impostor"
    )


# ------------------------------------------------------------
# Mean learned thresholds
# ------------------------------------------------------------

global_threshold_mean = threshold_results_df[
    threshold_results_df["scenario"] == "Global"
]["threshold"].mean()


bf_threshold_mean = threshold_results_df[
    (threshold_results_df["scenario"] == "Class_Specific") &
    (threshold_results_df["subgroup"] == "BF")
]["threshold"].mean()


wf_threshold_mean = threshold_results_df[
    (threshold_results_df["scenario"] == "Class_Specific") &
    (threshold_results_df["subgroup"] == "WF")
]["threshold"].mean()


plt.axvline(
    global_threshold_mean,
    color="black",
    linestyle="--",
    linewidth=2,
    label=(
        f"Global threshold = "
        f"{global_threshold_mean:.4f}"
    )
)


plt.axvline(
    bf_threshold_mean,
    color="blue",
    linestyle=":",
    linewidth=2,
    label=(
        f"BF threshold = "
        f"{bf_threshold_mean:.4f}"
    )
)


plt.axvline(
    wf_threshold_mean,
    color="red",
    linestyle=":",
    linewidth=2,
    label=(
        f"WF threshold = "
        f"{wf_threshold_mean:.4f}"
    )
)


plt.xlabel(
    "FaceNet Cosine Similarity",
    fontsize=13
)

plt.ylabel(
    "Density",
    fontsize=13
)

plt.title(
    "BFW FaceNet Score Distributions",
    fontsize=15,
    fontweight="bold"
)

plt.grid(
    True,
    linestyle="--",
    alpha=0.3
)

plt.legend()

plt.tight_layout()


plt.savefig(
    os.path.join(
        OUTPUT_ROOT,
        "score_distributions_with_thresholds.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 80)
print("FINAL CROSS-VALIDATED RESULTS")
print("=" * 80)


print("\nCLASS-SPECIFIC PERFORMANCE")

for _, row in summary_df[
    summary_df["scenario"] == "Class_Specific"
].iterrows():

    print(
        f"\n{row['subgroup']}"
    )

    print(
        f"  Threshold: "
        f"{row['threshold_mean']:.6f}"
    )

    print(
        f"  Accuracy: "
        f"{row['Accuracy_mean']:.4f}"
    )

    print(
        f"  F1: "
        f"{row['F1_mean']:.4f}"
    )

    print(
        f"  TAR: "
        f"{row['TAR_mean']:.4f}"
    )

    print(
        f"  FAR: "
        f"{row['FAR_mean']:.4f}"
    )

    print(
        f"  FRR: "
        f"{row['FRR_mean']:.4f}"
    )

    print(
        f"  Balanced Accuracy: "
        f"{row['Balanced_Accuracy_mean']:.4f}"
    )

    print(
        f"  AUC: "
        f"{row['AUC_mean']:.4f}"
    )


print("\nOVERALL PERFORMANCE")

print(
    f"\nGlobal threshold:"
)

print(
    f"  Accuracy: "
    f"{overall_mean['Global_Accuracy'].iloc[0]:.4f}"
)

print(
    f"  F1: "
    f"{overall_mean['Global_F1'].iloc[0]:.4f}"
)

print(
    f"  Balanced Accuracy: "
    f"{overall_mean['Global_Balanced_Accuracy'].iloc[0]:.4f}"
)


print(
    f"\nClass-specific thresholds:"
)

print(
    f"  Accuracy: "
    f"{overall_mean['Class_Specific_Accuracy'].iloc[0]:.4f}"
)

print(
    f"  F1: "
    f"{overall_mean['Class_Specific_F1'].iloc[0]:.4f}"
)

print(
    f"  Balanced Accuracy: "
    f"{overall_mean['Class_Specific_Balanced_Accuracy'].iloc[0]:.4f}"
)


print("\nBF/WF DISPARITY")

print(
    disparity_df.to_string(
        index=False
    )
)


# ============================================================
# OUTPUT FILES
# ============================================================

print("\n" + "=" * 80)
print("OUTPUT FILES")
print("=" * 80)

output_files = [

    "all_pair_scores.csv",

    "2fold_thresholds.csv",

    "2fold_test_results.csv",

    "cross_validated_summary.csv",

    "overall_test_performance.csv",

    "overall_mean_performance.csv",

    "bf_wf_disparity.csv",

    "DET_BF_WF.png",

    "score_distributions_with_thresholds.png"
]


for filename in output_files:

    print(
        os.path.join(
            OUTPUT_ROOT,
            filename
        )
    )


print("\nDONE.")

