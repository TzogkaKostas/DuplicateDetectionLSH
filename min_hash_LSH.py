
import pandas as pd
from datasketch import MinHash, MinHashLSH

train_file = "q2a/corpusTrain.csv"
test_file = "q2a/corpusTest.csv"
THRESHOLD = 0.8


def get_train_data():
	return pd.read_csv(train_file, sep=',')

def get_test_data():
	return pd.read_csv(test_file, sep=',')

def get_min_hash(content):
	min_hash = MinHash(num_perm=128)
	for word in content:
		min_hash.update(word.encode('utf8'))

	return min_hash

def create_LSH_index(df_train):
	lsh = MinHashLSH(threshold=THRESHOLD, num_perm=128)
	for index, row in df_train.iterrows():
		lsh.insert(row['Id'], get_min_hash(row['Content']))

	return lsh

def run_quriers(df_train):

	for index, row in df_train.iterrows():
		result = lsh.query(get_min_hash(row['Content']))
		print("Approximate neighbours with Jaccard similarity > TODO.TODO", result)



if __name__ == "__main__":
	train_data = get_train_data()
	lsh = create_LSH_index(train_data)

	test_data = get_test_data()
	run_quriers(test_data)