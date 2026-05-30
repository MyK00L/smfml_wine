import numpy as np


def sigma(z: float) -> float:
	if z < -32:
		return 0.0
	return 1.0 / (1.0 + np.exp(-z))


def kernel_sum(alpha: np.ndarray, x: np.ndarray, xs: np.ndarray, kernel) -> float:
	if alpha.size == 0:
		return 0.0
	values = np.fromiter((kernel(xi, xs) for xi in x), dtype=float, count=x.shape[0])
	return float(np.dot(alpha, values))


class kernel_logistic:
	def __init__(self, kernel, x: np.ndarray, alpha: np.ndarray):
		self.kernel = kernel
		self.x = x
		self.alpha = alpha

	def predict_prob(self, x: np.ndarray) -> float:
		z = kernel_sum(self.alpha, self.x, x, self.kernel)
		return sigma(z)

	def predict(self, x: np.ndarray) -> float:
		p = self.predict_prob(x)
		return 1.0 if p >= 0.5 else -1.0


def kernel_logistic_sgd(T: int, xy: np.ndarray, params: list[float], kernel) -> kernel_logistic:
	lr, lamb = params
	rng = np.random.default_rng(seed=42)
	x = np.empty((0, xy.shape[1] - 1))
	alpha = np.empty(0, dtype=float)

	for ri in rng.integers(low=0, high=xy.shape[0], size=T):
		xs = xy[ri, :-1]
		ys = xy[ri, -1]

		if alpha.size > 0:
			alpha *= 1.0 - lr * lamb
			keep = np.abs(alpha) > 1e-12
			if not np.all(keep):
				alpha = alpha[keep]
				x = x[keep, :]

		z = kernel_sum(alpha, x, xs, kernel)
		alpha = np.append(alpha, lr * ys * sigma(-ys * z))
		x = np.vstack([x, xs])

	return kernel_logistic(kernel=kernel, x=x, alpha=alpha)
