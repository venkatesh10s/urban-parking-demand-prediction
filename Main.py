import pandas as pd
import numpy as np
from Informer import attention #loading informer attention layer
from sklearn.preprocessing import MinMaxScaler
import pickle
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from keras.models import Sequential, load_model, Model
from keras.layers import Dense, Conv1D, MaxPooling1D, Flatten, Activation, RepeatVector, Input
from keras.layers import LSTM, GRU, Bidirectional #class for LSTM training
import os
from keras.layers import Dropout
from keras.callbacks import ModelCheckpoint
#=================flask code starts here
from flask import Flask, render_template, request, redirect, url_for, session,send_from_directory
import pymysql

app = Flask(__name__)
app.secret_key = 'welcome'

dataset = pd.read_csv("Dataset/Smart_Parking_Management.csv")
dataset['Date'] = pd.to_datetime(dataset['Date'])
dataset['year'] = dataset['Date'].dt.year
dataset['month'] = dataset['Date'].dt.month
dataset['day'] = dataset['Date'].dt.day
dataset['hour'] = dataset['Date'].dt.hour
dataset['minutes'] = dataset['Date'].dt.minute

Y = dataset['Entry'].ravel()
dataset.drop(['Date', 'Entry'], axis = 1,inplace=True)

X = dataset.values
scaler = MinMaxScaler((0,1))
X = scaler.fit_transform(X)
scaler1 = MinMaxScaler((0,1))
Y = Y.reshape(-1, 1)
Y = scaler1.fit_transform(Y)

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
data = np.load("model/data.npy", allow_pickle=True)
X_train, X_test, y_train, y_test = data
X_train1 = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
X_test1 = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

def getModel():
    extension_model = Sequential()
    #defining convolution layer
    extension_model.add(Conv1D(filters=64, kernel_size = 2, activation = 'relu', input_shape = (X_train1.shape[1], X_train1.shape[2])))
    extension_model.add(Conv1D(filters=32, kernel_size = 2, activation = 'relu'))
    extension_model.add(MaxPooling1D(pool_size = 1))
    extension_model.add(Flatten())
    extension_model.add(RepeatVector(2))
    #Adding informeer attention layer
    extension_model.add(attention(return_sequences=True,name='attention'))
    #add extended XLSTM layer
    extension_units = [64, 32]
    for i in range(len(extension_units) - 1):
        extension_model.add(LSTM(units=extension_units[i], return_sequences=True))
    extension_model.add(LSTM(extension_units[1], return_sequences=True))
    #adding extension BIGRU layer to optimize features from both ends
    extension_model.add(Bidirectional(LSTM(32, activation = 'relu')))
    #adding dense layer
    extension_model.add(Dense(units = 32))
    extension_model.add(Dense(units = 1))
    #compile and train the model
    extension_model.compile(optimizer="adam", loss='mean_squared_error')
    extension_model.load_weights("model/extension_weights.keras")
    return extension_model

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
            return render_template('UserScreen.html', msg="<span class='success-text'>Welcome "+user+"</span>")
        else:
            return render_template('UserLogin.html', msg="<span class='error-text'>Invalid login details</span>")

@app.route('/Logout')
def Logout():
    return render_template('index.html', msg='')

@app.route('/PredictAction', methods=['GET', 'POST'])
def PredictAction():
    if request.method == 'POST':
        global scaler1, scaler2, label_encoder
        extension_model = getModel()
        testData = pd.read_csv("Dataset/testData.csv")#load test data
        data = testData.values
        testData['Date'] = pd.to_datetime(testData['Date'])#convert date to numeric time series data
        testData['year'] = testData['Date'].dt.year
        testData['month'] = testData['Date'].dt.month
        testData['day'] = testData['Date'].dt.day
        testData['hour'] = testData['Date'].dt.hour
        testData['minutes'] = testData['Date'].dt.minute
        testData.drop(['Date'], axis = 1,inplace=True)
        testData = testData.values    
        testData = scaler.transform(testData)#normalizing dataset features
        testData = np.reshape(testData, (testData.shape[0], testData.shape[1], 1))
        predict = extension_model.predict(testData)#applying extension XLSTM-BIGRU model to predict battery SOH
        predict = predict.reshape(-1, 1)
        predict = scaler1.inverse_transform(predict)
        predict = predict.ravel()
        output = '<table class="results-table"><thead><tr>'
        output += '<th>Test Data Variables</th>'
        output += '<th>Predicted Parking Demand</th></tr></thead><tbody>'
        for i in range(len(predict)):
            output += "<tr>"
            output += '<td>'+str(data[i])+'</td>'
            output += '<td><span class="prediction-value">'+str(round(predict[i],3))+'</span></td>'                 
        output += "</tbody></table>"             
        return render_template('UserScreen.html', msg=output)

if __name__ == '__main__':
    app.run()    
