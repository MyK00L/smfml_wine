import data
import svm
import kernel_svm
import logistic
import kernel_logistic
import numpy as np
import cross_validation
from matplotlib import pyplot as plt


def quadratic_kernel(x, y):
	return (1 + np.inner(x, y)) ** 2


def gaussian_kernel(x, y, gamma=1.0):
	# return np.exp(-(np.linalg.norm(x - y) ** 2) / (2 * gamma))
	return np.exp(-np.inner(x - y, x - y) / (2 * gamma))


def linear_kernel(x, y):
	return np.inner(x, y)


def hinge_loss(model, test):
	x = test[:, :-1]
	y = test[:, -1]
	losses = np.array([max(0, 1 - yi * model.predict_raw(xi)) for xi, yi in zip(x, y)])
	return np.mean(losses)


def logistic_loss(model, test):
	x = test[:, :-1]
	y = test[:, -1]
	losses = np.array([np.log(1 + np.exp(-yi * model.predict_raw(xi))) for xi, yi in zip(x, y)])
	return np.mean(losses)


def accuracy(model, test):
	x = test[:, :-1]
	y = test[:, -1]
	preds = np.array([model.predict(xi) for xi in x])
	return np.mean(preds == y)


def recall(model, test):
	x = test[:, :-1]
	y = test[:, -1]
	preds = np.array([model.predict(xi) for xi in x])
	return np.sum((preds == 1) & (y == 1)) / np.sum(y == 1)


def precision(model, test):
	x = test[:, :-1]
	y = test[:, -1]
	preds = np.array([model.predict(xi) for xi in x])
	return np.sum((preds == 1) & (y == 1)) / np.sum(preds == 1)


def f1_score(model, test):
	p = precision(model, test)
	r = recall(model, test)
	return 2 * p * r / (p + r) if p + r > 0 else 0.0


class stats:
	def __init__(self, acc, rec, prec, f1):
		self.acc = acc
		self.rec = rec
		self.prec = prec
		self.f1 = f1


def graph_loss(name, model_train, loss_fn, train, test, it, step):
	test_losses = []
	train_losses = []
	for its in range(0, it, step):
		model = model_train(its, train)
		test_losses.append(loss_fn(model, test))
		train_losses.append(loss_fn(model, train))
	print(name, "final test loss:", test_losses[-1], "final train loss:", train_losses[-1])
	plt.plot(range(0, it, step), test_losses, label="Test Loss")
	plt.plot(range(0, it, step), train_losses, label="Train Loss")
	plt.xlabel("iterations")
	plt.ylabel("loss")
	plt.legend()
	plt.savefig(f"out/{name}_loss_graph.svg")
	plt.close()


def analyze_model(name, model_train, param_options, train, test, tuning_its, training_its) -> stats:
	params, pts = cross_validation.hyperparameter_tuning_kfold(
		lambda t, p: model_train(tuning_its, t, p),
		train,
		5,
		param_options,
	)

	if name == "svm":
		print("graphing svm loss")
		graph_loss(
			name,
			lambda its, train: model_train(its, train, params),
			hinge_loss,
			train,
			test,
			8000,
			100,
		)
	elif name == "logistic":
		print("graphing logistic loss")
		graph_loss(
			name,
			lambda its, train: model_train(its, train, params),
			logistic_loss,
			train,
			test,
			8000,
			100,
		)

	model = model_train(training_its, train, params)
	acc = accuracy(model, test)
	rec = recall(model, test)
	prec = precision(model, test)
	f1 = f1_score(model, test)
	print(acc, rec, prec, f1)

	if len(param_options) == 2:
		# plot 3rd dimension as color
		x = [p[0] for p in pts.keys()]  # ty:ignore[not-subscriptable]
		y = [p[1] for p in pts.keys()]  # ty:ignore[not-subscriptable]
		z = list(pts.values())
		plt.scatter(x, y, c=z, cmap="viridis")
		plt.xlabel("learning rate")
		plt.ylabel("lambda")
		plt.title(f"{name} hyperparameter tuning")
		plt.colorbar(label="accuracy")
		plt.savefig(f"out/{name}_hyper.svg")
		plt.close()
	else:
		plt.plot(list(pts.keys()), list(pts.values()))
		plt.xlabel("lambda")
		plt.ylabel("accuracy")
		plt.title(f"{name} hyperparameter tuning")
		plt.savefig(f"out/{name}_hyper.svg")
		plt.close()

	return stats(acc, rec, prec, f1)


def main():
	data.observations()
	[train, test] = data.get_processed_dataset()

	its_multiplier = 1
	tuning_its = int(1000 * its_multiplier)
	training_its = int(4000 * its_multiplier)
	kernel_tuning_its = int(200 * its_multiplier)
	kernel_training_its = int(2000 * its_multiplier)

	lambda_options_many = list(map(float, np.arange(0.001, 1, 0.01)))
	lambda_options_few = [0.01, 0.1, 0.5, 0.75]
	lr_options = [0.001, 0.01, 0.1, 0.5, 1]

	print("training set size:", len(train), "test set size:", len(test))
	print("svm")
	svm_stats = analyze_model(
		"svm", svm.pegasos, [lambda_options_many], train, test, tuning_its, training_its
	)
	print("logistic")
	logistic_stats = analyze_model(
		"logistic",
		logistic.logistic_sdg,
		[lambda_options_few, lr_options],
		train,
		test,
		tuning_its,
		training_its,
	)
	print("svm_quadratic")
	svm_quadratic_stats = analyze_model(
		"svm_quadratic",
		lambda t, train, p: kernel_svm.kernel_pegasos(t, train, p, quadratic_kernel),
		[lambda_options_few],
		train,
		test,
		kernel_tuning_its,
		kernel_training_its,
	)
	print("svm_gaussian")
	svm_gaussian_stats = analyze_model(
		"svm_gaussian",
		lambda t, train, p: kernel_svm.kernel_pegasos(t, train, p, gaussian_kernel),
		[lambda_options_few],
		train,
		test,
		kernel_tuning_its,
		kernel_training_its,
	)
	print("logistic_quadratic")
	logistic_quadratic_stats = analyze_model(
		"logistic_quadratic",
		lambda t, train, p: kernel_logistic.kernel_logistic_sgd(t, train, p, quadratic_kernel),
		[lambda_options_few, lr_options],
		train,
		test,
		kernel_tuning_its,
		kernel_training_its,
	)
	print("logistic_gaussian")
	logistic_gaussian_stats = analyze_model(
		"logistic_gaussian",
		lambda t, train, p: kernel_logistic.kernel_logistic_sgd(t, train, p, gaussian_kernel),
		[lambda_options_few, lr_options],
		train,
		test,
		kernel_tuning_its,
		kernel_training_its,
	)

	print("results:")
	print(svm_stats.acc, svm_stats.rec, svm_stats.prec, svm_stats.f1)
	print(logistic_stats.acc, logistic_stats.rec, logistic_stats.prec, logistic_stats.f1)
	print(
		svm_quadratic_stats.acc,
		svm_quadratic_stats.rec,
		svm_quadratic_stats.prec,
		svm_quadratic_stats.f1,
	)
	print(
		svm_gaussian_stats.acc,
		svm_gaussian_stats.rec,
		svm_gaussian_stats.prec,
		svm_gaussian_stats.f1,
	)
	print(
		logistic_quadratic_stats.acc,
		logistic_quadratic_stats.rec,
		logistic_quadratic_stats.prec,
		logistic_quadratic_stats.f1,
	)
	print(
		logistic_gaussian_stats.acc,
		logistic_gaussian_stats.rec,
		logistic_gaussian_stats.prec,
		logistic_gaussian_stats.f1,
	)

	# plots
	models = [
		"svm",
		"logistic",
		"svm_quadratic",
		"svm_gaussian",
		"logistic_quadratic",
		"logistic_gaussian",
	]

	# accuracies plot
	accs = [
		svm_stats.acc,
		logistic_stats.acc,
		svm_quadratic_stats.acc,
		svm_gaussian_stats.acc,
		logistic_quadratic_stats.acc,
		logistic_gaussian_stats.acc,
	]
	plt.bar(models, accs)
	plt.xticks(rotation=90)
	plt.xlabel("model")
	plt.ylabel("accuracy")
	plt.title("model accuracies")
	plt.savefig("out/model_accuracies.svg")
	plt.close()

	# recall plot
	recs = [
		svm_stats.rec,
		logistic_stats.rec,
		svm_quadratic_stats.rec,
		svm_gaussian_stats.rec,
		logistic_quadratic_stats.rec,
		logistic_gaussian_stats.rec,
	]
	plt.bar(models, recs)
	plt.xticks(rotation=90)
	plt.xlabel("model")
	plt.ylabel("recall")
	plt.title("model recalls")
	plt.savefig("out/model_recalls.svg")
	plt.close()

	# precision plot
	precs = [
		svm_stats.prec,
		logistic_stats.prec,
		svm_quadratic_stats.prec,
		svm_gaussian_stats.prec,
		logistic_quadratic_stats.prec,
		logistic_gaussian_stats.prec,
	]
	plt.bar(models, precs)
	plt.xticks(rotation=90)
	plt.xlabel("model")
	plt.ylabel("precision")
	plt.title("model precisions")
	plt.savefig("out/model_precisions.svg")
	plt.close()

	# f1 plot
	f1s = [
		svm_stats.f1,
		logistic_stats.f1,
		svm_quadratic_stats.f1,
		svm_gaussian_stats.f1,
		logistic_quadratic_stats.f1,
		logistic_gaussian_stats.f1,
	]
	plt.bar(models, f1s)
	plt.xticks(rotation=90)
	plt.xlabel("model")
	plt.ylabel("f1 score")
	plt.title("model f1 scores")
	plt.savefig("out/model_f1s.svg")
	plt.close()


if __name__ == "__main__":
	main()
