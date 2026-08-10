import pandas as pd #pandas to read and explore dataset
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
#=================flask code starts here
from flask import Flask, render_template, request, redirect, url_for, session,send_from_directory




app = Flask(__name__)
app.secret_key = 'welcome'

dataset = pd.read_csv(r"C:\Users\DELL\PycharmProjects\AnaemiaPrediction\.venv\AnaemiaPredictionXAI\Dataset/anemia.csv")
dataset.fillna(dataset.mean(), inplace = True)#replace missing values with mean
Y = dataset['Result'].ravel()
Y = Y.astype('int')
dataset.drop(['Result'], axis = 1,inplace=True)

#extracting X & Y training features and then normalizing extracted features
X = dataset.values
scaler = StandardScaler()
X = scaler.fit_transform(X)#normalize features


X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
data = np.load(r"C:\Users\DELL\PycharmProjects\AnaemiaPrediction\.venv\AnaemiaPredictionXAI\model/data.npy", allow_pickle=True)
X_train, X_test, y_train, y_test = data
xg = XGBClassifier(n_estimators=2)
rf =RandomForestClassifier(n_estimators=2)
estimators = [('xg', xg), ('rf', rf)]
hybrid_model = VotingClassifier(estimators = estimators, voting='hard')
hybrid_model.fit(X_train, y_train)

@app.route('/Predict', methods=['GET', 'POST'])
def predictView():
    return render_template('Predict.html', msg='')

@app.route('/index', methods=['GET', 'POST'])
def index():
    return render_template('index.html', msg='')

@app.route('/UserLogin', methods=['GET', 'POST'])
def UserLogin():
    return render_template('UserLogin.html', msg='')

@app.route('/UserLoginAction', methods=['GET', 'POST'])
def UserLoginAction():
    if request.method == 'POST' and 't1' in request.form and 't2' in request.form:
        user = request.form['t1']
        password = request.form['t2']
        if user == "admin" and password == "admin":
            return render_template('UserScreen.html', msg="<font size=3 color=blue>Welcome "+user+"</font>")
        else:
            return render_template('UserLogin.html', msg="<font size=3 color=red>Invalid login details</font>")

@app.route('/Logout')
def Logout():
    return render_template('index.html', msg='')

@app.route('/PredictAction', methods=['GET', 'POST'])
def PredictAction():
    if request.method == 'POST':
        global scaler, hybrid_model
        labels = ['Not Anemic', 'Anemic']
        testData = pd.read_csv(r"C:\Users\DELL\PycharmProjects\AnaemiaPrediction\.venv\AnaemiaPredictionXAI\Dataset/testData.csv")#load test data
        data = testData.values
        testData.fillna(dataset.mean(), inplace = True)#replace misisng values with mean    
        testData = testData.values    
        testData = scaler.transform(testData)#normalize test data
        predict = hybrid_model.predict(testData)#apply extension hybrid model to predict anemia
        output = '<table border=1 align=center width=100%><tr>'
        output += '<th><font size="3" color="black">Test Data</font></th>'
        output += '<th><font size="3" color="blue">Predicted Anaemia Status</font></th></tr>'
        for i in range(len(predict)):
            output += "<tr>"
            output += '<td><font size="3" color="black">'+str(data[i])+'</font></td>'
            if predict[i] == 0:
                output += '<td><font size="4" color="green">'+labels[predict[i]]+'</font></td>'
            else:
                output += '<td><font size="4" color="red">'+labels[predict[i]]+'</font></td>'    
        output += "</table><br/><br/><br/><br/>"             
        return render_template('UserScreen.html', msg=output)

if __name__ == '__main__':
    app.run()    
