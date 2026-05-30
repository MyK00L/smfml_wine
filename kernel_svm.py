import numpy as np


def g(alpha, y, x, xs, kernel):
	if len(alpha) == 0:
		return 0
	return np.sum(alpha * y * np.apply_along_axis(lambda xi: kernel(xi, xs), 1, x))


class kernel_svm:
	def __init__(self, kernel, x: np.ndarray, y: np.ndarray, alpha: np.ndarray):
		self.kernel = kernel
		self.x = x
		self.y = y
		self.alpha = alpha

	def predict(self, x: np.ndarray) -> float:
		return 1.0 if g(self.alpha, self.y, self.x, x, self.kernel) >= 0 else -1.0


def kernel_pegasos(T: int, xy: np.ndarray, lamb: float, kernel) -> kernel_svm:
	rng = np.random.default_rng(seed=42)
	x = xy[:, :-1]
	y = xy[:, -1]
	alpha = np.zeros(y.shape)
	gz = alpha > 0
	t = 0
	for ri in rng.integers(low=0, high=xy.shape[0], size=T):
		xs = xy[ri, :-1]
		ys = xy[ri, -1]
		t += 1
		if ys * g(alpha[gz], y[gz], x[gz, :], xs, kernel) < 1:
			alpha *= 1 - 1 / t
			alpha[ri] += 1 / (lamb * t)
			gz[ri] = True
		else:
			alpha *= 1 - 1 / t
	return kernel_svm(kernel=kernel, x=xy[gz, :-1], y=xy[gz, -1], alpha=alpha[gz])
