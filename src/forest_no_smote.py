from sklearn import tree
from sklearn.ensemble import RandomForestClassifier
from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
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
    rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced', min_samples_leaf=5)
    x = dataset.drop(["match"], axis=1)
    y = dataset["match"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    rf.fit(x_train, y_train)

    y_prob = rf.predict_proba(x_test)[:, 1]
    y_pred = (y_prob > 0.35).astype(int)

    result = pd.DataFrame(x_test)
    result["match"] = y_pred
    result["probs"] = y_prob
    result_sorted = result.sort_values(by="probs", ascending=False)
    result_sorted.to_csv("../data/results/result_tree.csv")

    testing_data = pd.DataFrame(x_test)
    testing_data.to_csv("../data/results/testing_data.csv")

    print(classification_report(y_test, y_pred))

    result_smote = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Confusion Matrix with class weights")
    plt.show()