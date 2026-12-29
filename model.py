from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss
import numpy as np
import pandas as pd


def sample(seed=42):
    rng = np.random.default_rng(seed)
    n = 16000
    dates = pd.Series(pd.date_range("2016-01-01", periods=n, freq="4h"))
    x = pd.DataFrame({"prior_orders": rng.poisson(2, n), "recency": rng.uniform(1, 365, n)})
    return rng, dates, x


def split(dates):
    cutoff = pd.Timestamp("2022-01-01")
    return dates + pd.Timedelta(days=550) < cutoff, dates >= cutoff

params = {
    'max_depth': 6,
    'num_leaves': 85,
    'learning_rate': 0.4252855262581736,
    'n_estimators': 97,
    'subsample_for_bin': 20939,
    'min_split_gain': 0.4315742176594859,
    'min_child_weight': 0.14828546799639075,
    'min_child_samples': 517,
    'subsample': 0.6025099298395489,
    'colsample_bytree': 0.6644049294813017,
    'colsample_bynode': 0.5355571300199268,
    'reg_alpha': 0.43028534327245993,
    'reg_lambda': 0.9472395962214282,
    'scale_pos_weight': 1.7387781257610269,
    'objective': 'binary',
    'boosting_type': 'dart',
    'random_state': 42,
    'force_row_wise': True
    }

def kontrast_score(y_true, y_score):
    import pandas as pd
    df = pd.DataFrame({'label': y_true, 'score': y_score})
    grouped = df.groupby('label')['score'].mean()
    if 0 in grouped and 1 in grouped:
        return float(grouped[1] - grouped[0])
    return 0.0


def run():
    rng, dates, x = sample()
    p = 1 / (1 + np.exp(0.5 - 0.6*x.prior_orders + 0.006*x.recency))
    y = rng.binomial(1, p)
    train, test = split(dates)
    model = CalibratedClassifierCV(
        LGBMClassifier(**params, verbosity=-1, n_jobs=2), method="sigmoid", cv=5
    )
    model.fit(x[train], y[train])
    scores = model.predict_proba(x[test])[:, 1]
    return dict(auc=roc_auc_score(y[test], scores),
                brier=brier_score_loss(y[test], scores),
                contrast=kontrast_score(y[test], scores))


if __name__ == "__main__":
    print(run())
