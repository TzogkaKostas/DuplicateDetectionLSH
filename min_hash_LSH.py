import pandas as pd
from datasketch import MinHash, MinHashLSH

train_file = "q2a/corpusTrain.csv"
test_file = "q2a/corpusTest.csv"


def get_train_data(train_file):
	return pd.read_csv(train_file, sep=',')

def get_test_data(test_file):
	return pd.read_csv(test_file, sep=',')

def get_min_hash(content, num_of_pers):
	min_hash = MinHash(num_perm=num_of_pers)
	for word in content:
		min_hash.update(word.encode('utf8'))

	return min_hash

def create_minHash_LSH_index(df_train, threshold, num_of_pers):
	lsh = MinHashLSH(threshold=threshold, num_perm=num_of_pers)
	i = 0
	with lsh.insertion_session() as session:
		for _, row in df_train.iterrows():
			session.insert(row['Id'], get_min_hash(row['Content'], num_of_pers))

			# if i == 100:
			# 	break
			# i = i + 1

	return lsh

def get_row(df_train, ids):
	return df_train.loc[df_train['Id'] == ids[0]]['Content'].values[0]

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

def get_exact_question(test_question, df_train):
	i = 0
	for train_question in df_train['Content']:
		if train_question.strip() == test_question:
			return True
		# if i == 3:
		# 	break
		# i += 1
	
	return False

def run_exact_queries(df_train, df_test):
	num_of_duplicates = 0
	i = 0
	for test_question in df_test['Content']:
		if get_exact_question(test_question, df_train) == True:
			num_of_duplicates += 1

		# if i == 3:
		# 	break
		# i += 1

	print("Exact duplicates: ", num_of_duplicates)



if __name__ == "__main__":
	df_train = get_train_data(train_file)
	df_test = get_test_data(test_file)

	# run_exact_queries(df_train, df_test)

	lsh = create_minHash_LSH_index(df_train, 0.8, 16)
	run_minHash_lsh_queries(lsh, df_train, df_test, 16)