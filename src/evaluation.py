
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)
import matplotlib.pyplot as plt
import seaborn as sns

#model evaluation with different metrics for multiclass classification
def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Évalue un modèle de classification multiclasse.

    Parameters
    ----------
    model : modèle sklearn entraîné
    X_test : données de test
    y_test : vraies classes
    model_name : nom du modèle

    Returns
    -------
    metrics : dictionnaire des métriques
    y_pred : prédictions du modèle
    """

    y_pred = model.predict(X_test)

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
        "Precision Macro": precision_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "Recall Macro": recall_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "F1 Macro": f1_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "Precision Weighted": precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "Recall Weighted": recall_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "F1 Weighted": f1_score(
            y_test, y_pred, average="weighted", zero_division=0
        )
    }

    print(f"\n===== {model_name} =====")
    display(pd.DataFrame([metrics]).set_index("Model").round(3))

    print("\nClassification Report :")
    print(classification_report(y_test, y_pred, zero_division=0))

    return metrics, y_pred


#confusion matrix for multiclass classification
def plot_confusion_matrix(
    y_test,
    y_pred,
    model,
    model_name="Model",
    normalize=True
):

    classes = model.classes_

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=classes,
        normalize="true" if normalize else None
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes
    )

    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")

    title = "Matrice de confusion normalisée" if normalize else "Matrice de confusion"
    plt.title(f"{title} - {model_name}")

    plt.tight_layout()
    plt.show()

#feature importance for tree-based models

from sklearn.inspection import permutation_importance


def plot_feature_importance(
    model,
    X_test,
    y_test,
    model_name="Model",
    scoring="f1_macro",
    n_repeats=10
):

    importance = permutation_importance(
        model,
        X_test,
        y_test,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=42
    )

    results = pd.DataFrame({
        "Variable": X_test.columns,
        "Importance": importance.importances_mean,
        "Std": importance.importances_std
    }).sort_values("Importance", ascending=True)

    plt.figure(figsize=(10, 7))

    plt.barh(
        results["Variable"],
        results["Importance"],
        xerr=results["Std"]
    )

    plt.xlabel("Diminution du F1 Macro")
    plt.title(f"Importance des variables - {model_name}")
    plt.tight_layout()
    plt.show()

    return results

# performance by class
def plot_classification_metrics(y_test, y_pred, model, model_name="Model"):

    classes = model.classes_

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=classes,
        zero_division=0
    )

    results = pd.DataFrame({
        "Classe": classes,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    }).set_index("Classe")

    results.plot(
        kind="bar",
        figsize=(10, 6),
        ylim=(0, 1),
        width=0.8
    )

    plt.title(f"Performances par classe - {model_name}")
    plt.ylabel("Score")
    plt.xlabel("Classe")
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

    return results


#model comparison
def compare_models(models, X_test, y_test, plot=True):

    results = []

    for name, model in models.items():

        y_pred = model.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
            "Precision Macro": precision_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "Recall Macro": recall_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "F1 Macro": f1_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "F1 Weighted": f1_score(
                y_test, y_pred, average="weighted", zero_division=0
            )
        })

    comparison = pd.DataFrame(results).set_index("Model")

    # Affichage du tableau
    display(comparison.round(3).style.highlight_max(
        axis=0,
        color="lightgreen"
    ))

    # Graphique comparatif
    if plot:

        metrics_to_plot = [
            "Accuracy",
            "Balanced Accuracy",
            "F1 Macro",
            "F1 Weighted"
        ]

        comparison[metrics_to_plot].plot(
            kind="bar",
            figsize=(11, 6),
            ylim=(0, 1),
            width=0.8
        )

        plt.title("Comparaison des performances des modèles")
        plt.ylabel("Score")
        plt.xlabel("Modèles")
        plt.xticks(rotation=30, ha="right")
        plt.legend(loc="lower right")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.show()

    return comparison


