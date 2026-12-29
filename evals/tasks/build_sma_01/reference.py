def target_weights(data):
    close = data["close"]
    selected = close.rolling(10).mean() > close.rolling(50).mean()
    return selected.astype(float) / 12
