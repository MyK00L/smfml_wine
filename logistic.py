import numpy as np


def sigma(z: float) -> float:
	return 1.0 / (1.0 + np.exp(-z))


class logistic:
	def __init__(self, w: np.ndarray):
		self.w = w

	def predict_raw(self, x: np.ndarray) -> float:
		return np.dot(self.w, x)

	def predict_prob(self, x: np.ndarray) -> float:
		return sigma(np.dot(self.w, x))

	def predict(self, x: np.ndarray) -> float:
		p = self.predict_prob(x)
		return 1.0 if p >= 0.5 else -1.0


def logistic_sdg(T: int, xy: np.ndarray, params: list[float]) -> logistic:
	rng = np.random.default_rng(seed=42)
	w = np.zeros(xy.shape[1] - 1)
	lr, lamb = params
	for ri in rng.integers(low=0, high=xy.shape[0], size=T):
		xs = xy[ri, :-1]
		ys = xy[ri, -1]
		grad = -sigma(-ys * np.dot(w, xs)) * ys * xs + lamb * w
		w = w - lr * grad
	return logistic(w)
