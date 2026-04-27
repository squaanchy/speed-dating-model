from gini import calculate_impurity


def get_gini(dataset):
    l = []
    for i in dataset.columns:
        prob = dataset[i].value_counts(normalize=True)
        val = calculate_impurity(prob)
        l.append(val)
    return min(l), list(dataset)[l.index(min(l))]
