def filtering(dataset):
    for i in range(len(dataset)):
        for j in dataset.columns:
            val = dataset.at[i, j]
            if isinstance(val, bytes):
                dataset.at[i, j] = val.decode("utf-8")
            elif isinstance(val, str) and val.startswith("b'") and val.endswith("'"):
                dataset.at[i, j] = val[2:-1]
    return dataset