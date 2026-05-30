import json
import pandas as pd
from ucimlrepo.dotdict import dotdict

DATA_DIR = "data"


class DatasetNotFoundError(Exception):
	pass


def fetch_ucirepo_wines_local():
	name = None
	id = 186

	# fetch metadata from API
	data = None
	try:
		with open(DATA_DIR + "/dataset.json", "r") as f:
			data = json.load(f)
	except:  # noqa: E722
		raise DatasetNotFoundError("no local data")

	# verify that dataset exists
	if data["status"] != 200:
		error_msg = data["message"] if "message" in data else "Dataset not found in repository"
		raise DatasetNotFoundError(error_msg)

	# extract ID, name, and URL from metadata
	metadata = data["data"]
	if not id:
		id = metadata["uci_id"]
	elif not name:
		name = metadata["name"]

	# parse into dataframe using pandas
	df = None
	try:
		df = pd.read_csv(DATA_DIR + "/data.csv")
	except:  # noqa: E722
		raise DatasetNotFoundError(
			'Error reading data csv file for "{}" dataset (id={}).'.format(name, id)
		)

	if df.empty:
		raise DatasetNotFoundError(
			'Error reading data csv file for "{}" dataset (id={}).'.format(name, id)
		)

	# header line should be variable names
	headers = df.columns

	# feature information, class labels
	variables = metadata["variables"]
	del metadata["variables"]  # moved from metadata to a separate property

	# organize variables into IDs, features, or targets
	variables_by_role = {"ID": [], "Feature": [], "Target": [], "Other": []}
	for variable in variables:
		if variable["role"] not in variables_by_role:
			raise ValueError('Role must be one of "ID", "Feature", or "Target", or "Other"')
		variables_by_role[variable["role"]].append(variable["name"])

	# extract dataframes for each variable role
	ids_df = df[variables_by_role["ID"]] if len(variables_by_role["ID"]) > 0 else None
	features_df = (
		df[variables_by_role["Feature"]] if len(variables_by_role["Feature"]) > 0 else None
	)
	targets_df = df[variables_by_role["Target"]] if len(variables_by_role["Target"]) > 0 else None

	# place all varieties of dataframes in data object
	data = {
		"ids": ids_df,
		"features": features_df,
		"targets": targets_df,
		"original": df,
		"headers": headers,
	}

	# convert variables from JSON structure to tabular structure for easier visualization
	variables = pd.DataFrame.from_records(variables)

	# alternative usage?:
	# variables.age.role or variables.slope.description
	# print(variables) -> json-like dict with keys [name] -> details

	# make nested metadata fields accessible via dot notation
	metadata["additional_info"] = (
		dotdict(metadata["additional_info"]) if metadata["additional_info"] else None
	)
	metadata["intro_paper"] = dotdict(metadata["intro_paper"]) if metadata["intro_paper"] else None

	# construct result object
	result = {"data": dotdict(data), "metadata": dotdict(metadata), "variables": variables}

	# convert to dictionary with dot notation
	return dotdict(result)
