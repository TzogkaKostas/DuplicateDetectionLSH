import pandas as pd
import nltk
from nltk import pos_tag
from nltk.corpus import wordnet as wn
from nltk.tokenize import word_tokenize 
from nltk.stem import WordNetLemmatizer


train_file_q2b = "q2b/train.csv"
test_file_q2b = "q2b/test_without_labels.csv"


def get_train_data(train_file):
	return pd.read_csv(train_file, sep=',')

def get_test_data(test_file):
	return pd.read_csv(test_file, sep=',')

# WordNetLemmatizer 'understands' only 4 tags. Every word, not
# tagged as 'ADJ', 'ADV' or 'VERB' (VBD, VBG, VBN, ...), is consired as a NOUN. 
# In order to avoid this, every tag is converted (wordnet_pos_code).
def wordnet_pos_code(tag):
	if tag in ['JJ', 'JJR', 'JJS']:
		return wn.ADJ
	elif tag in ['RB', 'RBR', 'RBS']:
		return wn.ADV
	elif tag in ['NN', 'NNS', 'NNP', 'NNPS']:
		return wn.NOUN
	elif tag in ['VB', 'VBD', 'VBG', 'VBN', 'VBP', 'VBZ']:
		return wn.VERB
	return wn.NOUN 

def lemmas(data):
	lemmatizer = WordNetLemmatizer() 

	# Lemmatize each word depending on its tag. 
	return [lemmatizer.lemmatize(token, pos=wordnet_pos_code(tag)) 
 			for token, tag in data]

def _lemmatization(data):
	try:
		data = lemmas(data)
	except LookupError:
		nltk.download('punkt')
		nltk.download('wordnet')
		nltk.download('averaged_perceptron_tagger')
		data = lemmas(data)
	return ' '.join(data)

def lemmatization(questions):
	new_questions = []
	for question in questions:
		# tokenize the comment and find POS tag for each word
		question_with_tags = pos_tag(word_tokenize(question))
		new_questions.append(_lemmatization(question_with_tags))

	return new_questions

def pre_processing(df):
	df.fillna(' ', inplace=True)

	df["Combined"] = df["Question1"] + ' ' + df["Question2"]

	# convert all characters to lowercase
	df['Combined'] = df['Combined'].str.lower()

	# remove all specials characters ('.', ',', '\n' ...)
	df['Combined'] = df['Combined'].str.replace('[^a-z]+', ' ')

	df['Combined'] = lemmatization(df['Combined'].tolist())

	return df

def has_empty_cell(df, column):
	i = 0
	for cell in df[column]:
		if (pd.isnull(cell)):
			print(i , cell)
			return True
		i += 1
	return False

if __name__ == "__main__":
	df_train = get_train_data(train_file_q2b)
	df_test = get_test_data(test_file_q2b)

	df_train = pre_processing(df_train)
	df_test = pre_processing(df_test)

	# create optimized files
	with open("q2b/train_combined.csv", 'w+') as file:
		file.write(df_train.to_csv(index=False, sep=','))

	with open("q2b/test_combined.csv", 'w+') as file:
		file.write(df_test.to_csv(index=False, sep=','))
