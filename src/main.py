import pandas as pd
import forest_no_smote
import joblib

data = pd.read_csv('../data/clean_data.csv')
model_tree = forest_no_smote.random_forest(data)
joblib.dump(model_tree, '../models/model_tree.pkl')

# RESULT : LESS FALSE POSITIVES = BETTER, SO CHOOSE RANDOM FORESTS LOL :D