import pandas as pd 
import sklearn.neighbors as ng 
from sklearn.metrics import r2_score,mean_squared_error,accuracy_score,confusion_matrix
from sklearn.model_selection import train_test_split
import math
import joblib as jb

mydata=pd.read_csv("iris.csv")
x=mydata[["SepalLengthCm","SepalWidthCm","PetalLengthCm","PetalWidthCm"]]
y=mydata[["Species"]]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)

knn_iris_model=ng.KNeighborsClassifier(n_neighbors=3)
knn_iris_model.fit(x_train,y_train)

test_result=knn_iris_model.predict(x_test)
jb.dump(knn_iris_model,"knn_iris_model.pkl")
print("Accuracy score",accuracy_score(y_test,test_result)*100)
print("confusion_matrix",confusion_matrix(y_test,test_result))
