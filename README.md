Text Classification: Naive Bayes vs. Logistic Regression

This project sorts text documents into 20 topics, such as sports, politics, science and religion. It trains two classic machine learning models on the 20 Newsgroups dataset and compares them.

Results
Model	Test accuracy	Weighted F1
Multinomial Naive Bayes	81.69%	0.81
Logistic Regression	83.24%	0.83

Logistic Regression is more accurate. Naive Bayes is close behind and trains in under a second, while Logistic Regression takes about 20 to 40 seconds.

The notebook prints accuracy. To see precision, recall and F1 for every topic, add this line at the end:

python
print(classification_report(y_test, lr_pred, target_names=test_data.target_names))
Where the model makes mistakes

Most errors are between topics that share vocabulary:

Actual topic	Predicted topic	Documents
talk.politics.misc	talk.politics.guns	92
talk.religion.misc	soc.religion.christian	43
comp.windows.x	comp.os.ms-windows.misc	41

Confusion matrix for Logistic Regression

How it works
Data: the standard split of 20 Newsgroups, with 11,314 training and 7,532 test documents.
Features: English stop words are removed, then each document becomes a TF-IDF vector. This gives about 130,000 features.
Models: Multinomial Naive Bayes with Laplace smoothing (alpha=1.0), and Logistic Regression with up to 1,000 iterations.
Evaluation: accuracy on the test set, and a confusion matrix for Logistic Regression.
Run it

Open Text_Classification.ipynb in Google Colab or Jupyter and run all cells. The dataset downloads automatically.

To run it on your own computer, install the packages first:

bash
pip install numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook Text_Classification.ipynb
Acknowledgement

I made this project to learn text classification. The notebook is based on a CS 725 (Foundations of Machine Learning) course project at IIT Bombay by Pamanji Nagaraju, Harshit Singh Bhomawat, Avi Chourasiya, Sumit Kumar and Ketan Patil.
