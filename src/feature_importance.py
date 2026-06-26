import matplotlib.pyplot as plt
import pandas as pd

def plot_feature_importance(model, feature_names):

    importance = model.feature_importances_

    data = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importance
    })

    data = data.sort_values(
        by="Importance",
        ascending=False
    )

    plt.figure(figsize=(8,5))

    plt.bar(
        data["Feature"],
        data["Importance"]
    )

    plt.title("Feature Importance")
    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        "images/feature_importance.png"
    )

    plt.show()