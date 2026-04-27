from sklearn import tree
from sklearn.ensemble import RandomForestClassifier
from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import pandas as pd

def build_tree(dataset):
    classifier = tree.DecisionTreeClassifier(criterion='gini')
    ds = dataset.drop(["match"], axis=1)
    model = classifier.fit(dataset[ds.columns], dataset["match"])
    fig = plt.figure(figsize=(5, 20))
    graph = tree.plot_tree(classifier, filled=True)
    plt.savefig("tree.png")
    plt.show()

def random_forest(dataset):
    rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight={0: 1, 1:2})
    x = dataset.drop(["match"], axis=1)
    y = dataset["match"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

    rf.fit(x_train, y_train)
    y_pred = rf.predict(x_test)

    smote = SMOTE()
    x_resampled, y_resampled = smote.fit_resample(x_train, y_train)
    model_smote = RandomForestClassifier(n_estimators=300, random_state=42, class_weight={0: 1, 1:1.5})
    model_smote.fit(x_resampled, y_resampled)
    y_prob = model_smote.predict_proba(x_test)[:, 1]
    y_pred_smote = (y_prob > 0.35).astype(int)

    result = pd.DataFrame(y_pred_smote)
    result.to_csv("../data/results/result_tree.csv")

    print(classification_report(y_test, y_pred_smote))
    print(y_prob)

    result_smote = ConfusionMatrixDisplay.from_predictions(y_test, y_pred_smote)
    plt.title("Confusion Matrix with SMOTE")
    plt.show()