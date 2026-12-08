def add_large_mean(frame):
    ranks = frame.groupby("date")[["L3_tree", "L8_neural"]].rank(method="average", pct=True)
    frame["L38_mean"] = .5*(ranks.L3_tree+ranks.L8_neural)
