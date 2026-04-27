def calculate_impurity(probabilities):
    return abs(1 - sum(probabilities ** 2))