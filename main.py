import pandas as pd
from datasketch import MinHash, MinHashLSH
from simhash import Simhash, SimhashIndex
from math import log10

train_file = "q2a/corpusTrain.csv"
test_file = "q2a/corpusTest.csv"


def get_train_data(train_file):
	return pd.read_csv(train_file, sep=',')

def get_test_data(test_file):
	return pd.read_csv(test_file, sep=',')

# Exact
def similarity_function(q1, q2, name):
	if name == "jaccard":
		value = q1.jaccard(q2)
	elif name == "cosine":
		value = q1.distance(q2)
	
	return value

def hash_function(content, perms, name):
	if name == "minhash":
		return get_min_hash(content, perms)
	elif name == "simhash":
		return Simhash(content)

def is_there_exact_question(test_question, df_train, threshold, perms, 
		hash_name, similarity_name):

	i = 0
	for train_question in df_train['Content']:
		q1 = hash_function(train_question, perms, hash_name)
		q2 = hash_function(test_question, perms, hash_name)

		if similarity_function(q1, q2, similarity_name) > threshold:
			return True

		# if i == 3:
		# 	break
		# i += 1
	
	return False

def run_exact_queries(df_train, df_test, threshold, perms, hash_function,
		similarity_function):
	num_of_duplicates = 0
	i = 0
	for test_question in df_test['Content']:
		if is_there_exact_question(test_question, df_train, threshold, 
				perms, hash_function, similarity_function) == True:
			num_of_duplicates += 1

		# if i == 3:
		# 	break
		# i += 1

	print("Exact duplicates: ", num_of_duplicates)

# MinHash
def get_min_hash(content, perms):
	min_hash = MinHash(num_perm=perms)
	for word in content:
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
			# num_of_duplicates += len(ids)
			num_of_duplicates += 1


		# if i == 100:
		# 	break
		# i = i + 1

	print("LSH duplicates: ", num_of_duplicates)

# SimHash
def get_params(size):
	eps = 0.1
	dimension = int(log10(size)//(eps**2))
	K_param = 2
	return eps, dimension, K_param

def create_simHash_LSH_index(df_train, K_param):
	i = 0
	objects = []
	for _, row in df_train.iterrows():
		objects.append((row['Id'], Simhash(row['Content'])))

		# if i == 10:
			# break
		# i = i + 1

	return SimhashIndex(objects, k=K_param)

def run_sim_hash_lsh_queries(simHash_lsh, df_test):
	i = 0
	num_of_duplicates = 0
	for _, row in df_test.iterrows():
		ids = simHash_lsh.get_near_dups(Simhash(row['Content']))
		print(ids)
		if ids:
			print(ids[0])
			num_of_duplicates += 1

		if i == 3:
			break
		i = i + 1

	print("LSH duplicates: ", num_of_duplicates)


if __name__ == "__main__":
	df_train = get_train_data(train_file)
	df_test = get_test_data(test_file)

	# Exact - Cosine
	# run_exact_queries(df_train, df_test, 0.8, -1, "simhash", "cosine")
	# exit()

	# Exact - jaccard
	run_exact_queries(df_train, df_test, 0.8, 16, "minhash", "jaccard")
	exit()

	# LSH - jaccard
	eps, dimension, K_param = get_params(df_train.shape[0])
	print("size, eps^2, dimension, K", df_train.shape[0], eps**2, dimension, K_param)
	simHash_lsh = create_simHash_LSH_index(df_train, 3)
	run_sim_hash_lsh_queries(simHash_lsh, df_test)

	# LSH - cosine
	lsh = create_minHash_LSH_index(df_train, 0.8, 16)
	run_minHash_lsh_queries(lsh, df_train, df_test, 16)