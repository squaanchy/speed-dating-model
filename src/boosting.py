from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pandas as pd
from xgboost import XGBClassifier


def xgboosting(dataset):
    xg = XGBClassifier(n_estimators=300, random_state=42, class_weight='balanced', min_samples_leaf=5)
    x = dataset.drop(["match"], axis=1)
    y = dataset["match"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

    xg.fit(x_train, y_train)

    y_prob = xg.predict_proba(x_test)[:, 1]
    y_pred = (y_prob > 0.35).astype(int)

    result = pd.DataFrame(y_pred)
    result.to_csv("../data/results/result_boosting.csv")

    print(classification_report(y_test, y_pred))
    print(y_prob)

    result_smote = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Confusion Matrix with XGBOOSTING")
    plt.show()