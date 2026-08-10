import pandas as pd #pandas to read and explore dataset
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn import svm
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
import pickle

dataset = pd.read_csv("Dataset/anemia.csv")
dataset.fillna(dataset.mean(), inplace = True)#replace missing values with mean
Y = dataset['Result'].ravel()
Y = Y.astype('int')
dataset.drop(['Result'], axis = 1,inplace=True)

#extracting X & Y training features and then normalizing extracted features
X = dataset.values
scaler = StandardScaler()
X = scaler.fit_transform(X)#normalize features


X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
#data = [X_train, X_test, y_train, y_test]
#data = np.save('model/data', data)
data = np.load("model/data.npy", allow_pickle=True)
X_train, X_test, y_train, y_test = data

dt_cls = DecisionTreeClassifier(min_weight_fraction_leaf=0.2)
dt_cls.fit(X_train, y_train)
predict = dt_cls.predict(X_test)
acc = accuracy_score(y_test, predict)
print(acc)

knn_cls = KNeighborsClassifier(n_neighbors=908)
knn_cls.fit(X_train, y_train)
predict = knn_cls.predict(X_test)
acc = accuracy_score(y_test, predict)
print(acc)

svm_cls = svm.SVC()
svm_cls.fit(X_train, y_train)
predict = svm_cls.predict(X_test)
acc = accuracy_score(y_test, predict)
print(acc)

gb_cls = GradientBoostingClassifier(min_weight_fraction_leaf=0.49, learning_rate=2.4)
gb_cls.fit(X_train, y_train)
predict = gb_cls.predict(X_test)
acc = accuracy_score(y_test, predict)
print(acc)


xg = XGBClassifier(n_estimators=2)
rf =RandomForestClassifier(n_estimators=2)
estimators = [('xg', xg), ('rf', rf)]
hybrid_model = VotingClassifier(estimators = estimators, voting='hard')
hybrid_model.fit(X_train, y_train)
predict = hybrid_model.predict(X_test)
acc = accuracy_score(y_test, predict)
print(acc)

