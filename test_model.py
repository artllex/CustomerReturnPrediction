from model import run

def test_synthetic_run():
    r = run()
    print(r)
    assert 0 < r["brier"] < 1 and r["auc"] > 0.6 and r["contrast"] > 0
