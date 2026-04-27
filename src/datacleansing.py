import pandas as pd
import bytefilter as bt
from best_gini import get_gini

ds = pd.read_csv('../data/speeddating.csv')
ds = ds.rename(columns={"d_age": "age_diff"})

df = ds.loc[:, ~ds.columns.str.startswith("d_")]
cd = df.loc[:, ~df.columns.str.endswith("partner")]
ccd = cd.loc[:, ~cd.columns.str.startswith("decision")]


clean_data = bt.filtering(ccd)
clean_data.dropna(inplace=True)
clean_data.drop(columns=["wave", "has_null", "field", "race", "race_o", "gender"], inplace=True)

clean_data.to_csv('clean_data.csv')
print(get_gini(clean_data))

