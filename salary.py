#LABEL ENCODER

import pandas as pd 
import matplotlib.pyplot as mt
import sklearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder

mydata=pd.read_csv("salary.csv")
x=mydata[["qualification"]]
y=mydata[["salary"]]

le=LabelEncoder()
x_new=le.transform(x)

mt.scatter(x_new,y)
mt.show()

model=lm.LinearRegression()
model.fit(x_new,y)
print(model.predict([[0]]))
