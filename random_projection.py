import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.random_projection import GaussianRandomProjection
from simhash import Simhash, SimhashIndex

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

def create_simHash_LSH_index(X_train, df_train, K_param):
	i = 0
	objects = []
	for vector, id in zip(X_train, df_train['Id']):
		print(vector)
		val = Simhash(vector)
		print(val)
		objects += [(str(id), Simhash(vector))]

		if i == 10:
			break
		i = i + 1

	return SimhashIndex(objects, K_param)

def run_sim_hash_lsh_queries(simHash_lsh, X_test):
	i = 0
	num_of_duplicates = 0
	for vector in X_test:
		ids = simHash_lsh.get_near_dups(SimhashIndex(vector))
		if ids:
			# num_of_duplicates += len(ids)
			num_of_duplicates += 1
		
		if i == 10:
			break
		i = i + 1

	print("LSH duplicates: ", num_of_duplicates)

if __name__ == "__main__":

	df_train = get_train_data(train_file)
	df_test = get_test_data(test_file)

	X_train, X_test = data_vectorization(df_train, df_test)
	dimension = X_train.shape[1]

	transformer = GaussianRandomProjection(3)
	X_train_projected = transformer.fit_transform(X_train)
	X_test_projected = transformer.transform(X_test)

	simHash_lsh = create_simHash_LSH_index(X_train_projected, df_train, 3)

	run_sim_hash_lsh_queries(simHash_lsh, X_test_projected)

