import numpy as np


class svm:
	def __init__(self, w: np.ndarray):
		self.w = w

	def predict_raw(self, x: np.ndarray) -> float:
		return np.dot(self.w, x)

	def predict(self, x: np.ndarray) -> float:
		return 1.0 if np.dot(self.w, x) >= 0 else -1.0


def pegasos(T: int, xy: np.ndarray, lamb: float) -> svm:
	rng = np.random.default_rng(seed=42)
	w = np.zeros(xy.shape[1] - 1)
	t = 0
	for ri in rng.integers(low=0, high=xy.shape[0], size=T):
		t += 1
		x = xy[ri, :-1]
		y = xy[ri, -1]
		if y * np.dot(w, x) < 1:
			w = (1 - 1 / t) * w + y * x / (lamb * t)
		else:
			w = (1 - 1 / t) * w
	return svm(w)
