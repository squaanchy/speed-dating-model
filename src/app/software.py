import gradio as gr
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


def random_forest(threshold, test_data=None):
    ds = pd.read_csv('clean_data.csv')
    rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced', min_samples_leaf=5)
    x = ds.drop(["match"], axis=1)
    y = ds["match"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    rf.fit(x_train, y_train)

    if test_data is not None:
        y_prob = rf.predict_proba(test_data.name)[:, 1]
    else:
        y_prob = rf.predict_proba(x_test)[:, 1]
    y_pred = (y_prob > threshold).astype(int)
    result = pd.DataFrame(x_test)
    result["match"] = y_pred
    result["probs"] = y_prob
    result_sorted = result.sort_values(by="probs", ascending=False)
    testing_data = pd.DataFrame(x_test)

    fig, ax = plt.subplots()
    result_smote = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)


    return ds, result_sorted, classification_report(y_test, y_pred), fig


class Application:
    def __init__(self, func, shareable=True):
        self.func = func
        self.demo = gr.Interface(fn=func, inputs=[gr.Slider(0, 1, value=0.5, label="*Classification Threshold (Recommended: 0.35)"), gr.File(label='Upload the test data here (optional)')], outputs=[gr.DataFrame(label='Results'), gr.Textbox(label='Model statistics'), gr.Plot(label='Confusion Matrix')])
        self.shareable = shareable
        with gr.Blocks(theme=gr.themes.Monochrome()) as demo:
            with gr.Row():
                with gr.Column(scale=1):
                    threshold = gr.Slider(0, 1, value=0.5, label="*Classification Threshold (Recommended: 0.35)")
                    file_input = gr.File(label='Upload the test data here (optional)')
                    plot = gr.Plot(label='Confusion Matrix')
            with gr.Row():
                with gr.Column(scale=2):
                    dataset = gr.DataFrame(label='Dataset Used')
                    result = gr.DataFrame(label='Results')
                    stats = gr.Textbox(label='Model statistics')


            btn = gr.Button("Run")
            btn.click(
                    fn=self.func,
                    inputs=[threshold, file_input],
                    outputs=[dataset, result, stats, plot]
                )
            demo.launch(share=True)

data = pd.read_csv("clean_data.csv")

app = Application(random_forest)
