import pandas as pd
from datasketch import MinHash, MinHashLSH
from simhash import Simhash, SimhashIndex
from math import log10
from sklearn.metrics.pairwise import cosine_similarity
# from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from nltk import word_tokenize
import time
import logging
from scipy.spatial.distance import cdist


train_file_q2a = "q2a/corpusTrain.csv"
test_file_q2a = "q2a/corpusTest.csv"

train_file_q2b = "q2a/train.csv"
test_file_q2b = "q2a/test_without_labels.csv"


def get_train_data(train_file):
	return pd.read_csv(train_file, sep=',')

def get_test_data(test_file):
	return pd.read_csv(test_file, sep=',')

def data_vectorization(train_data, test_data):
	vectorizer = CountVectorizer(stop_words='english', binary=True)
	X_train = vectorizer.fit_transform(train_data)
	X_test = vectorizer.transform(test_data)

	return X_train, X_test

def _jaccard_similarity(list1, list2):
	intersection = len(list(set(list1).intersection(list2)))
	union = (len(list1) + len(list2)) - intersection
	
	if union == 0:
		 return 1

	return float(intersection) / union
	
def jaccard_similarity(text1, text2):
	return _jaccard_similarity(word_tokenize(text1), word_tokenize(text2))

def is_there_exact_question(test_question, train_data, threshold):
	i = 0
	for train_question in train_data:
		# if jaccard_similarity(train_question, test_question) > threshold:
		if cdist(train_question, test_question, 'jaccard') > threshold:
			return True

		if i == 100:
			break
		i += 1
	
	return False

def run_exact_queries_jaccard(train_data, test_data, threshold):
	num_of_duplicates = 0
	for i in range(test_data.shape[0]):
		max_jaccard_value = max(cdist(test_data[i], train_data)[0])
		if max_jaccard_value > threshold:
			num_of_duplicates += 1

		if i == 3:
			break
		# i += 1

	print("Exact duplicates: ", num_of_duplicates)

def run_exact_queries_cosine(train_data, test_data, threshold):
	num_of_duplicates = 0
	for i in range(test_data.shape[0]):
		max_cosine_value = max(cosine_similarity(test_data[i], train_data)[0])
		if max_cosine_value > threshold:
			num_of_duplicates += 1

		# if i == 3:
			# break

	print("Exact duplicates: ", num_of_duplicates)

# MinHash
def get_min_hash(content, perms):
	min_hash = MinHash(num_perm=perms)
	for word in word_tokenize(content):
		min_hash.update(word.encode('utf8'))

	return min_hash

def create_minHash_LSH_index(df_train, threshold, perms):
	lsh = MinHashLSH(threshold=threshold, num_perm=perms)
	i = 0
	with lsh.insertion_session() as session:
		for _, row in df_train.iterrows():
			session.insert(row['Id'], get_min_hash(row['Content'], perms))

			# if i == 100:
			# 	break
			# i = i + 1

	return lsh

def run_minHash_lsh_queries(lsh, df_train, df_test, num_of_pers):
	i = 0
	num_of_duplicates = 0
	for _, row in df_test.iterrows():
		ids = lsh.query(get_min_hash(row['Content'], num_of_pers))
		if ids:
			num_of_duplicates += 1


		# if i == 100:
		# 	break
		# i = i + 1

	return num_of_duplicates

# SimHash
def get_params(size):
	eps = 0.1
	dimension = int(log10(size)//(eps**2))
	K_param = 2
	# print("size, eps^2, dimension, K", df_train.shape[0], eps**2, 
	# 		dimension, K_param)
	return eps, dimension, K_param

def create_simHash_LSH_index(df_train, K_param):
	i = 0
	objects = []
	for _, row in df_train.iterrows():
		objects.append((row['Id'], Simhash(word_tokenize(row['Content']))))

		if i == 10000:
			break
		i = i + 1

	return SimhashIndex(objects, k=K_param)

def get_train_vectors_by_ids(X_train, ids):
	return X_train[ids,:]

def get_test_vector_by_id(X_test, test_id):
	return X_test[test_id]

def is_there_duplicate(X_train, X_test, train_ids, test_id, threshold):
	train_vectors = get_train_vectors_by_ids(X_train, list(map(int, train_ids)))
	test_vector = get_test_vector_by_id(X_test, int(test_id))

	if train_vectors.shape[0] == 0 or test_vector.shape[0] == 0:
		return False

	max_cosine_value = max(cosine_similarity(test_vector, train_vectors)[0])
	if max_cosine_value > threshold:
		return True
	
	return False

def run_sim_hash_lsh_queries(simHash_lsh, df_test, X_train, X_test, threshold):
	i = 0
	logging.getLogger("simhash").disabled = True
	num_of_duplicates = 0
	for _, row in df_test.iterrows():
		ids = simHash_lsh.get_near_dups(Simhash(word_tokenize(row['Content'])))

		if is_there_duplicate(X_train, X_test, ids, row['Id'], threshold) == True:
			num_of_duplicates += 1

		if i == 100:
			break
		i = i + 1

	return num_of_duplicates


if __name__ == "__main__":
	df_train = get_train_data(train_file_q2b)
	df_test = get_test_data(test_file_q2b)










	exit()



	df_train = get_train_data(train_file_q2a)
	df_test = get_test_data(test_file_q2a)

	######################### Exact - Jaccard #########################
	print("\t\t\tExact - Jaccard:")
	start = time.time()
	X_train, X_test = data_vectorization(df_train['Content'], df_test['Content'])
	print(type(X_train))
	print(type(X_test))
	print(X_train.shape)
	print(X_test.shape)
	# run_exact_queries_jaccard(X_train, X_test, 0.8)
	print(cdist(X_test, X_train, 'jaccard'))
	print("QueryTime: ", time.time() - start)
	exit()



	######################### Exact - Cosine #########################
	# print("\t\t\tExact - Cosine:")
	# start = time.time()
	# X_train, X_test = data_vectorization(df_train['Content'], df_test['Content'])
	# run_exact_queries_cosine(X_train, X_test, 0.8)
	# print("QueryTime: ", time.time() - start)
	# exit()



	######################### LSH - cosine - simHash #########################
	print("\t\t\tLSH - Cosine - simHash:")
	X_train, X_test = data_vectorization(df_train['Content'], df_test['Content'])
	for K_param in range(6, 11):
		start = time.time()
		simHash_lsh = create_simHash_LSH_index(df_train, K_param)
		buildTile = time.time() - start
		print("BuildTime: ", buildTile, "- K:", K_param)

		start = time.time()
		duplicates = run_sim_hash_lsh_queries(simHash_lsh, df_test, X_train,
				X_test, 0.8)
		queryTime = time.time() - start
		print("QueryTime: ", queryTime)
		print("#Duplicates: ", duplicates)

		print("TotalTime: ", buildTile + queryTime, "\n")



	######################### LSH - jaccard - minHash #########################
	print("\t\t\tLSH - jaccard - minHash:")
	for num_of_perms in [16, 32, 64]:
		start = time.time()
		lsh = create_minHash_LSH_index(df_train, 0.8, num_of_perms)
		buildTile = time.time() - start
		print("BuildTime: ", buildTile, "- #Perms:", num_of_perms)

		start = time.time()
		duplicates = run_minHash_lsh_queries(lsh, df_train, df_test,
				num_of_perms)
		queryTime = time.time() - start
		print("QueryTime: ", queryTime)
		print("#Duplicates: ", duplicates)

		print("TotalTime: ", buildTile + queryTime, "\n")