import pandas as pd
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from statistics import stdev
from sklearn.model_selection import cross_val_score


train_file_combined = "q2b/train_combined.csv"
test_file_combined = "q2b/test_combined.csv"

def get_train_data(train_file):
	return pd.read_csv(train_file, sep=',')

def get_test_data(test_file):
	return pd.read_csv(test_file, sep=',')

def data_vectorization(train_data, test_data):
	vectorizer = TfidfVectorizer(stop_words='english')
	X_train = vectorizer.fit_transform(train_data)
	X_test = vectorizer.transform(test_data)

	return X_train, X_test

def evaluation(clf, X_train, y_train, cv=5):
	# precision_micro recall_micro f1_micro evaluation
	precisions = cross_val_score(clf, X_train, y_train, cv=cv, scoring='precision_weighted')
	print ('Precision (mean, stdev): ', np.mean(precisions), stdev(precisions), precisions)
	recalls = cross_val_score(clf, X_train, y_train, cv=cv, scoring='recall_weighted')
	print ('Recalls (mean, stdev): ', np.mean(recalls), stdev(recalls), precisions)
	f1s = cross_val_score(clf, X_train, y_train, cv=cv, scoring='f1_weighted')
	print ('F1 (mean, stdev): ', np.mean(f1s), stdev(f1s), precisions)

if __name__ == "__main__":
	df_train = get_train_data(train_file_combined)
	df_test = get_test_data(test_file_combined)

	X_train, X_test = data_vectorization(df_train['Combined'], df_test['Combined'])
	Y_train = df_train['IsDuplicate']


	print("MultinomialNB:")
	classifier = MultinomialNB(alpha=0.3)
	evaluation(classifier, X_train, Y_train)
