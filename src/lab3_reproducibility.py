from numpy.testing import assert_allclose

from src.lab3_config import load_lab3_config
from src.lab3_train import train_mode


def main():
    cfg = load_lab3_config()
    _, a, _, ya, pa, _ = train_mode("full", cfg)
    _, b, _, yb, pb, _ = train_mode("full", cfg)
    assert (ya == yb).all()
    assert_allclose(pa, pb, atol=0, rtol=0)
    print("PASS: повтор full-mode при фиксированном seed даёт идентичные предсказания.")
    print("Accuracy difference:", abs(a["accuracy"] - b["accuracy"]))


if __name__ == "__main__":
    main()
