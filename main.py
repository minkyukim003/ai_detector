import os
import json
from datetime import datetime

import numpy as np
from sklearn.metrics import accuracy_score

from src.combined_data_loader import load_data as load_combined_data
from src.data_loader import load_data as load_standard_data

from src.classifiers.regression_classifier import RegressionClassifier
from src.classifiers.svm_classifier import SVMClassifier
from src.classifiers.mlp_classifier import MLPClassifierModel

from src.evaluation.evaluation import evaluate_model


# ==========================================
# Experiment switches
# ==========================================

COMBINED = True
TRAIN = True
VALIDATE = True
TEST = True

# ONLY ADJUST IF COMBINED = True. 
# Default is False.
DEFACTIFY_ONLY_TEST = True

CROSS_DATASET = True


# ==========================================
# Helper functions
# ==========================================

def make_json_serializable(obj):

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, np.generic):
        return obj.item()

    if isinstance(obj, dict):
        return {
            str(key): make_json_serializable(value)
            for key, value in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(value) for value in obj]

    return obj


def save_metrics(metrics, filepath):

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(
            make_json_serializable(metrics),
            f,
            indent=4
        )


def evaluate_dataset(texts, labels, label_mapping, classifier):

    predictions = classifier.predict(texts)

    return evaluate_model(
        labels,
        predictions,
        label_names=[
            label_mapping[0],
            label_mapping[1]
        ]
    )


# ==========================================
# Main
# ==========================================

def main():

    # ==========================================
    # 1. Experiment configuration
    # ==========================================

    DATASET_NAME = "defactify_raid"

    EMBEDDING_METHOD = "tfidf"
    CLASSIFIER_NAME = "logistic_regression"

    if EMBEDDING_METHOD in ["tfidf", "count"]:
        embedding_config = {
            "max_features": 100000,
            "ngram_range": (1, 2),
            "min_df": 2,
            "stop_words": "english",
            "sublinear_tf": True
        }
    elif EMBEDDING_METHOD == "glove":
        embedding_config = {
            "glove_path": "/home/mkim24/home/graduate/nlp/ai_detector/embeddings/glove/glove.6B.100d.txt"
        }
    elif EMBEDDING_METHOD == "word2vec":
        embedding_config = {
            "embedding_dim": 100,
            "window": 5,
            "min_count": 2,
            "workers": 4,
            "epochs": 10
        }
    else:
        raise ValueError(f"Unsupported embedding method: {EMBEDDING_METHOD}")

    if CLASSIFIER_NAME in ['logistic_regression', 'svm']:
        classifier_config = {
            "max_iter": 5000,
            "C": 1.0,
            "class_weight": None
        }
    elif CLASSIFIER_NAME == 'mlp':
        classifier_config = {
            "hidden_layer_sizes": (128, 64),
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.0001,
            "batch_size": 256,
            "learning_rate_init": 0.001,
            "max_iter": 100,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 10
        }

    experiment_config = {
        "training_dataset": DATASET_NAME,
        "embedding_method": EMBEDDING_METHOD,
        "classifier": CLASSIFIER_NAME,
        "embedding_parameters": embedding_config,
        "classifier_parameters": classifier_config,
        "test_evaluation_dataset": (
            "defactify_test"
            if COMBINED and DEFACTIFY_ONLY_TEST
            else "combined_test"
            if COMBINED
            else "defactify_test"
    )
    }

    # ==========================================
    # 2. Create experiment directory
    # ==========================================

    experiment_name = f"{DATASET_NAME}_{EMBEDDING_METHOD}_{CLASSIFIER_NAME}"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    results_dir = os.path.join(
        "results",
        experiment_name,
        timestamp
    )

    os.makedirs(results_dir, exist_ok=True)

    results_filepath = os.path.join(
        results_dir,
        "metrics.json"
    )

    print(f"\nResults directory: {results_dir}")

    all_results = {
        "experiment_config": experiment_config,
        "training": None,
        "validation": None,
        "test": None,
        "cross_dataset_hc3": None
    }

    # ==========================================
    # 3. Load datasets
    # ==========================================

    if COMBINED == True:
        dataset = load_combined_data(DATASET_NAME)
    elif COMBINED == False:
        dataset = load_standard_data(DATASET_NAME)

    train_data = dataset["data"]["train"]
    validation_data = dataset["data"]["validation"]
    
    # ==========================================
    # Select test dataset
    # ==========================================

    if COMBINED and DEFACTIFY_ONLY_TEST:

        test_data = dataset["defactify_test"]
        test_dataset_name = "Defactify Test"

    else:

        test_data = dataset["data"]["test"]

        if COMBINED:
            test_dataset_name = "Combined Defactify + RAID Test"
        else:
            test_dataset_name = "Defactify Test"

    label_mapping = dataset["label_mapping"]

    print(f"\nSelected test dataset: {test_dataset_name}")

    print("\nDataset loaded successfully.")
    print(f"Training examples: {len(train_data['texts'])}")
    print(f"Validation examples: {len(validation_data['texts'])}")
    print(f"Test examples: {len(test_data['texts'])}")

    # ==========================================
    # 4. Configure classifier
    # ==========================================

    if CLASSIFIER_NAME == "logistic_regression":
        classifier = RegressionClassifier(
            embedding_method=EMBEDDING_METHOD,
            **embedding_config,
            **classifier_config
        )
    elif CLASSIFIER_NAME == "svm":
        classifier = SVMClassifier(
            embedding_method=EMBEDDING_METHOD,
            **embedding_config,
            **classifier_config
        )
    elif CLASSIFIER_NAME == "mlp":
        classifier = MLPClassifierModel(
            embedding_method=EMBEDDING_METHOD,
            **embedding_config,
            **classifier_config
        )
    

    # ==========================================
    # 5. Train or load classifier
    # ==========================================

    if TRAIN:

        print("\nStarting model training...")

        classifier.train(
            train_data["texts"],
            train_data["labels"]
        )

        classifier.save()

        train_predictions = classifier.predict(
            train_data["texts"]
        )

        train_accuracy = accuracy_score(
            train_data["labels"],
            train_predictions
        )

        print(f"Training accuracy: {train_accuracy:.4f}")

        all_results["training"] = {
            "accuracy": float(train_accuracy)
        }

    else:

        print("\nLoading previously trained model...")
        classifier.load()

    # ==========================================
    # 6. Validation evaluation
    # ==========================================

    if VALIDATE:

        print("\n========== VALIDATION RESULTS ==========")

        all_results["validation"] = evaluate_dataset(
            validation_data["texts"],
            validation_data["labels"],
            label_mapping,
            classifier
        )

    # ==========================================
    # 7. Test evaluation
    # ==========================================

    if TEST:

        print(f"\n========== {test_dataset_name.upper()} RESULTS ==========")

        all_results["test"] = evaluate_dataset(
            test_data["texts"],
            test_data["labels"],
            label_mapping,
            classifier
        )

    # ==========================================
    # 8. Cross-dataset evaluation: HC3
    # ==========================================

    if CROSS_DATASET:

        print(f"{'Metric':<15} {test_dataset_name:<30} {'HC3':<15}")
        print("-" * 60)

        if COMBINED == True:
            hc3_dataset = load_combined_data("hc3")
        elif COMBINED == False:
            hc3_dataset = load_standard_data("hc3")

        hc3_test = hc3_dataset["data"]["test"]
        hc3_label_mapping = hc3_dataset["label_mapping"]

        print(f"HC3 test examples: {len(hc3_test['texts'])}")

        all_results["cross_dataset_hc3"] = evaluate_dataset(
            hc3_test["texts"],
            hc3_test["labels"],
            hc3_label_mapping,
            classifier
        )

    # ==========================================
    # 9. Compare results
    # ==========================================

    if TEST and CROSS_DATASET:

        print("\n========== DATASET PERFORMANCE COMPARISON ==========")

        test_metrics = all_results["test"]
        hc3_metrics = all_results["cross_dataset_hc3"]

        print(f"{'Metric':<15} {'Defactify':<15} {'HC3':<15}")
        print("-" * 45)

        for metric in ["accuracy", "precision", "recall", "f1_score"]:

            print(
                f"{metric:<15} "
                f"{test_metrics[metric]:<15.4f} "
                f"{hc3_metrics[metric]:<15.4f}"
            )

    # ==========================================
    # 10. Save all results to JSON
    # ==========================================

    save_metrics(all_results, results_filepath)

    print("\n==========================================")
    print("Experiment completed.")
    print(f"Results saved to: {results_filepath}")
    print("==========================================")


if __name__ == "__main__":
    main()
