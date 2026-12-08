
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(y_true, y_pred, label_names=("Human", "AI")):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=list(label_names),
        output_dict=True,
        zero_division=0
    )

    print("\nOverall Metrics")
    print("-------------------------")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nClassification Report")
    print("-------------------------")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=list(label_names),
            zero_division=0
        )
    )

    print("Confusion Matrix")
    print("-------------------------")
    print(matrix)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }
