
def target_weights(data):
    close = data["close"]
    momentum = close / close.shift(28) - 1
    momentum = momentum[momentum.index.dayofweek == 6]
    top = momentum.rank(axis=1, ascending=False, method="first") <= 3
    weights = top.astype(float) / 3
    weights[momentum.notna().sum(axis=1) < 3] = 0.0
    return weights.reindex(close.index).ffill()
