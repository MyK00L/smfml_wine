import offline_ucimlrepo
import numpy as np
import matplotlib.pyplot as plt


# returns a pandas dataset
def get_original_dataset() -> offline_ucimlrepo.dotdict:
	# fetch dataset
	return offline_ucimlrepo.fetch_ucirepo_wines_local()


def get_dataset() -> np.ndarray:
	dataset = get_original_dataset()
	return dataset.data.original.values  # ty:ignore[possibly-missing-attribute, unresolved-attribute, unused-ignore-comment]


def get_column_labels() -> list[str]:
	dataset = get_original_dataset()
	return list(dataset.data.original.columns)  # ty:ignore[possibly-missing-attribute, unresolved-attribute, unused-ignore-comment]


# prints some statistical info on the dataset
def observations():
	xy = get_dataset()
	cl = get_column_labels()

	for col in range(xy.shape[1]):
		if cl[col] != "color":
			print(
				cl[col],
				"min:",
				xy[:, col].min(),
				"max:",
				xy[:, col].max(),
				"median:",
				np.median(xy[:, col]),
				"mean: {:.2f}".format(xy[:, col].mean()),
				"stddev: {:.2f}".format(xy[:, col].std()),
			)
		else:
			print(cl[col], "white", "red")
	ngood = (xy[:, 11] >= 6).sum()
	print(ngood, "good wines, ", xy.shape[0] - ngood, "bad wines")


def visualize():
	_, test = get_processed_dataset()
	for dim0 in range(10):
		for dim1 in range(dim0):
			x = test[:, dim0]
			y = test[:, dim1]
			c = np.where(test[:, 12] == 1, "blue", "red")
			plt.scatter(x, y, c=c)
			plt.xlabel(get_column_labels()[dim0])
			plt.ylabel(get_column_labels()[dim1])
			plt.title("test set visualization")
			plt.savefig(f"out/test_visualization_{dim0}_{dim1}.svg")
			plt.close()


# returns preprocessed dataset, already split into training and test sets
def get_processed_dataset() -> tuple[np.ndarray, np.ndarray]:
	np.random.seed(42)
	dataset = get_dataset()

	# balance classes and shuffle dataset
	np.random.shuffle(dataset)
	good = dataset[dataset[:, 11] >= 6]
	bad = dataset[dataset[:, 11] < 6]
	class_size = min(good.shape[0], bad.shape[0])
	good = good[:class_size, :]
	bad = bad[:class_size, :]
	dataset = np.concatenate([good, bad], axis=0)
	np.random.shuffle(dataset)

	ntrain = dataset.shape[0] * 7 // 10

	# standardize numerical columns
	x0 = np.array(dataset[:, 0:11], dtype=float)
	mean_x0_train = x0[:ntrain].sum(axis=0) / ntrain
	stddev_x0_train = np.sqrt(((x0[:ntrain] - mean_x0_train) ** 2).sum(axis=0) / ntrain)
	x1 = (x0 - mean_x0_train) / stddev_x0_train

	# color is 0-1 encoded
	xcol = dataset[:, 12:]
	xcol = np.vectorize(lambda col: 1 if col == "red" else 0, otypes=[float])(xcol)

	x = np.concatenate([x1, xcol], axis=1)

	# y is good (1, if quality>=6) or bad (-1, if quality<6)
	y0 = dataset[:, 11:12]
	y = np.array(y0 >= 6, dtype=float) * 2 - 1

	xy = np.array(np.concatenate([x, y], axis=1), dtype=float)

	np.random.shuffle(xy)

	# split training and test sets
	return xy[:ntrain, :], xy[ntrain:, :]
