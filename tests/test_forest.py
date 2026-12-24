"""RandomForest học trên số nguyên: đúng như bản gốc của scikit-learn, và không phụ thuộc vào sai số làm tròn."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error

from src.forest import IntegerForestClassifier, IntegerForestRegressor
from src.preprocessor import Preprocessor


@pytest.fixture(scope="module")
def parts(df):
    """(X_train, X_test, % mỡ, mức) trên 1500 dòng, đã qua tiền xử lý."""
    sample = df.sample(1500, random_state=0).reset_index(drop=True)
    X = Preprocessor().build_transformer().fit_transform(Preprocessor().transform_inputs(sample))
    return X[:1000], X[1000:], sample["fat_percentage"].to_numpy(), sample["experience_level"].to_numpy()


def test_regressor_matches_sklearn(parts):
    X, X_test, fat, _ = parts
    ours = IntegerForestRegressor(50, random_state=0).fit(X, fat[:1000]).predict(X_test)
    theirs = RandomForestRegressor(50, random_state=0).fit(X, fat[:1000]).predict(X_test)
    assert ours.min() > 5 and ours.max() < 40  # đã đổi về đơn vị % mỡ
    assert mean_absolute_error(fat[1000:], ours) == pytest.approx(mean_absolute_error(fat[1000:], theirs), abs=0.02)


def test_classifier_matches_sklearn(parts):
    X, X_test, _, level = parts
    model = IntegerForestClassifier(50, random_state=0).fit(X, level[:1000])
    theirs = RandomForestClassifier(50, random_state=0).fit(X, level[:1000])
    assert is_classifier(model) and list(model.classes_) == [1, 2, 3]
    assert np.allclose(model.predict_proba(X_test).sum(axis=1), 1)
    ours = accuracy_score(level[1000:], model.predict(X_test))
    assert ours == pytest.approx(accuracy_score(level[1000:], theirs.predict(X_test)), abs=0.02)


def test_clone_keeps_parameters():
    model = clone(IntegerForestClassifier(7, max_depth=3, min_samples_leaf=2, random_state=1))
    assert (model.n_estimators, model.max_depth, model.min_samples_leaf, model.max_features) == (7, 3, 2, "sqrt")
    assert clone(IntegerForestRegressor(5, scale=1)).scale == 1


def test_refuses_targets_too_large_to_sum_exactly():
    """Số thực 64 bit chỉ giữ đúng mọi số nguyên dưới 2^53; vượt ngưỡng thì không còn chắc giống nhau giữa các máy."""
    X, y = np.arange(2000.0).reshape(-1, 1), np.full(2000, 60_000.0)
    with pytest.raises(ValueError, match="scale"):
        IntegerForestRegressor(2).fit(X, y)
    assert IntegerForestRegressor(2, scale=0.01).fit(X, y).predict(X[:1])[0] == pytest.approx(60_000)


def _forest(task):
    forest = IntegerForestRegressor if task == "fat" else IntegerForestClassifier
    model = forest(10, max_features=0.5, random_state=0)
    model.bootstrap = False  # cây nào cũng học đủ dòng, hai lần chạy chỉ khác nhau ở thứ tự dòng
    return model


@pytest.mark.parametrize("task", ["fat", "level"])
def test_row_order_does_not_matter(parts, task):
    """Cộng số thực theo thứ tự khác thì bit cuối khác. Cộng số nguyên thì không, nên đảo dòng vẫn ra đúng cây cũ."""
    X, X_test, fat, level = parts
    y = (fat if task == "fat" else level)[:1000]
    order = np.random.default_rng(0).permutation(len(y))
    first = _forest(task).fit(X, y).predict(X_test)
    second = _forest(task).fit(X[order], y[order]).predict(X_test)
    assert np.array_equal(first, second)


def test_works_with_dataframes(parts):
    X, X_test, fat, _ = parts
    frame = pd.DataFrame(X)
    model = IntegerForestRegressor(5, random_state=0).fit(frame, pd.Series(fat[:1000]))
    assert np.array_equal(model.predict(pd.DataFrame(X_test)),
                          IntegerForestRegressor(5, random_state=0).fit(X, fat[:1000]).predict(X_test))
