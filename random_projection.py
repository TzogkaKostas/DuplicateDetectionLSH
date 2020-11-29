import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.random_projection import GaussianRandomProjection
from nearpy import Engine
from nearpy.hashes import RandomBinaryProjections
from math import log, log2, log10

train_file = "q2a/corpusTrain.csv"
test_file = "q2a/corpusTest.csv"

def get_train_data(train_file):
	return pd.read_csv(train_file, sep=',')

def get_test_data(test_file):
	return pd.read_csv(test_file, sep=',')

def data_vectorization(df_train, df_test):
	tfidf_vectorizer = CountVectorizer(stop_words='english')
	X_train = tfidf_vectorizer.fit_transform(df_train['Content'])
	X_test = tfidf_vectorizer.transform(df_test['Content'])

	return X_train, X_test

def create_random_projection_LSH_index(X_train, df_train, dimension, K_param):
	rbp = RandomBinaryProjections('rbp', K_param)
	engine = Engine(dimension, lshashes=[rbp])

	i = 0
	for vector, id in zip(X_train, df_train['Id']):
		engine.store_vector(vector.transpose(), id)

		# if i == 10:
		# 	break
		# i = i + 1

	return engine

def run_random_projection_lsh_queries(lsh, X_test):
	i = 0
	num_of_duplicates = 0
	for vector in X_test:
		ids = lsh.neighbours(vector.transpose())
		if ids:
			# num_of_duplicates += len(ids)
			num_of_duplicates += 1
		
		# if i == 10:
		# 	break
		i = i + 1
		print(i)

	print("LSH duplicates: ", num_of_duplicates)


if __name__ == "__main__":
	df_train = get_train_data(train_file)
	df_test = get_test_data(test_file)

	X_train, X_test = data_vectorization(df_train, df_test)

	eps = 0.1
	dimension = int(log10(df_train.shape[0])//(eps**2))
	K_param = 2
	print("size, eps^2, dimension, K", df_train.shape[0], eps**2, dimension, K_param)

	transformer = GaussianRandomProjection(dimension)
	X_train_projected = transformer.fit_transform(X_train)
	X_test_projected = transformer.transform(X_test)
	
	lsh = create_random_projection_LSH_index(X_train_projected, df_train, dimension, 2)
	print("done index")
	# exit()

	run_random_projection_lsh_queries(lsh, X_test_projected)