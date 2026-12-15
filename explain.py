"""Exact additive tree contributions in raw model units for the two ranking stages."""

from objectives import np, xgb, SEEDS, H


def contributions(X, y, m, peak, month, height, mode):
    """Fit on past months. Return mean raw-margin contributions plus predictions."""
    train = m < month
    test = m == month
    v = X[:, H.index(height), :21].astype(float)
    lo, hi = np.quantile(v[train], [0.01, 0.99], axis=0)
    xt = np.clip(v[train], lo, hi)
    xe = np.clip(v[test], lo, hi)
    output = []
    scores = []
    for s in SEEDS:
        common = dict(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.05,
            tree_method="hist",
            min_child_weight=2,
            reg_lambda=3,
            subsample=0.85,
            colsample_bytree=0.85,
            n_jobs=1,
            random_state=s,
        )
        if mode == "binary":
            z = y[train]
            model = xgb.XGBClassifier(
                **common, scale_pos_weight=float(np.sqrt((len(z) - z.sum()) / z.sum()))
            )
        elif mode == "q90":
            z = peak[train]
            model = xgb.XGBRegressor(
                **common, objective="reg:quantileerror", quantile_alpha=0.90
            )
        else:
            raise ValueError(mode)
        bst = model.fit(xt, z).get_booster()
        matrix = xgb.DMatrix(xe)
        con = bst.predict(matrix, pred_contribs=True).astype(float)
        np.testing.assert_allclose(
            con.sum(axis=1),
            bst.predict(matrix, output_margin=True),
            rtol=1e-5,
            atol=1e-5,
        )
        output.append(con)
        scores.append(bst.predict(matrix))
    return np.mean(output, axis=0), np.stack(scores)
