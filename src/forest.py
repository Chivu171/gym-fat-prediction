"""RandomForest học trên số nguyên, để máy nào chạy cũng ra đúng một kết quả.

Vấn đề: khi hai cách chia nhánh tốt ngang nhau, RandomForest của scikit-learn chọn theo bit cuối của số thực. Dữ liệu
này gặp chuyện đó rất nhiều: trong nhóm tập trên 1,5 giờ, chia theo giới tính hay theo cân nặng đều ra đúng hai nhóm
như nhau. Bit cuối lại khác nhau giữa các hệ điều hành (bản macOS được biên dịch với phép nhân-cộng gộp), nên cùng code,
cùng dữ liệu, cùng seed mà mỗi máy dựng ra cây khác nhau, kết quả lệch ở chữ số thứ ba.

Cách sửa: cho rừng học trên số nguyên. Cộng số nguyên không có sai số làm tròn, nên hai cách chia tốt ngang nhau luôn
bằng nhau tuyệt đối và máy nào cũng lấy cách gặp trước. Thuật toán và siêu tham số giữ nguyên như bản gốc.
"""

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestRegressor


class IntegerForestRegressor(RandomForestRegressor):
    """RandomForest hồi quy học trên nhãn × `scale`, làm tròn về số nguyên; dự đoán được chia lại cho `scale`.

    Mặc định `scale=10`: cột % mỡ có đúng một chữ số thập phân nên không mất thông tin.
    """

    def __init__(self, n_estimators=100, *, scale=10, max_depth=None, min_samples_leaf=1, max_features=1.0,
                 random_state=None, n_jobs=None):
        super().__init__(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, random_state=random_state, n_jobs=n_jobs)
        self.scale = scale

    def fit(self, X, y):
        target = np.rint(np.asarray(y, dtype=float) * self.scale)
        # Cây so sánh bình phương của các tổng; từ 2^53 trở lên, số thực 64 bit không còn giữ đúng mọi số nguyên
        if np.abs(target).sum() ** 2 >= 2 ** 53:
            raise ValueError("Tổng của nhãn quá lớn để tính chính xác, hãy giảm `scale`.")
        return super().fit(X, target)

    def predict(self, X):
        return super().predict(X) / self.scale


class IntegerForestClassifier(ClassifierMixin, RandomForestRegressor):
    """RandomForest phân loại học trên nhãn one-hot (0/1).

    Với nhãn 0/1, giảm sai số bình phương chính là giảm Gini, nên cách chia nhánh giống RandomForestClassifier. Xác suất
    của mỗi lớp vẫn là trung bình tỉ lệ lớp đó ở lá của các cây.
    """

    def __init__(self, n_estimators=100, *, max_depth=None, min_samples_leaf=1, max_features="sqrt",
                 random_state=None, n_jobs=None):
        super().__init__(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, random_state=random_state, n_jobs=n_jobs)

    def fit(self, X, y):
        self.classes_, codes = np.unique(y, return_inverse=True)
        return super().fit(X, np.eye(len(self.classes_))[codes])

    def predict_proba(self, X):
        return super().predict(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
