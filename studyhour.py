import pandas as pd
import sklearn.linear_model as lm
import matplotlib.pyplot as mt
mydata=pd.read_csv("score.csv")
x=mydata[["hours"]]
y=mydata[["score"]]
mt.scatter(x,y)
mt.show()
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[7]]))