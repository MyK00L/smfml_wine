import numpy as np


def kfold_cross_validation(model_fit, dataset, k):
	# np.random.shuffle(dataset)
	folds = np.array_split(dataset, k)
	accuracy_sum = 0
	for i in range(k):
		test = folds[i]
		train = np.concatenate(folds[:i] + folds[i + 1 :])

		model = model_fit(train)

		predictions = [model.predict(test[i, :-1]) for i in range(len(test))]
		accuracy = np.mean(predictions == test[:, -1])
		accuracy_sum += accuracy

	return accuracy_sum / k


def hyperparameter_tuning(
	fun, param_grid
) -> tuple[float, dict[float, float] | dict[tuple[float, float], float]]:
	best_score: float = -np.inf
	best_params = None
	pts: dict[float, float] | dict[tuple[float, float], float] = {}
	for params in param_grid:
		score = fun(params)
		pts[params] = score
		if score > best_score:
			best_score = score
			best_params = params
	assert best_params is not None

	return best_params, pts


def hyperparameter_tuning_kfold(
	model_fit, dataset, k, param_options
) -> tuple[float, dict[float, float] | dict[tuple[float, float], float]]:
	if len(param_options) == 2:
		param_grid = list(
			[
				tuple(p)
				for p in np.dstack(np.meshgrid(param_options[0], param_options[1])).reshape(-1, 2)
			]
		)
	else:
		param_grid = param_options[0]
	return hyperparameter_tuning(
		lambda p: kfold_cross_validation(lambda train: model_fit(train, p), dataset, k),
		param_grid,
	)
