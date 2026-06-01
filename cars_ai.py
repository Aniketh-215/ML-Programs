import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import joblib as jb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

md=pd.read_csv("car_data.csv")
brand=LabelEncoder()
fueltype=LabelEncoder()

md["Brand_enc"]=brand.fit_transform(md["Brand"])
md["Fueltype_enc"]=fueltype.fit_transform(md["FuelType"])

X=md[["Year","Brand","FuelType","Mileage"]]
Y=md[["Price"]]
print(X)
print(Y)

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2)
model=Sequential()
model.add(Dense(10,activation="relu",input_shape=(4,)))
model.add(Dense(10,activation="relu"))
model.add(Dense(10,activation="relu"))
model.add(Dense(1))
model.compile(optimizer="adam",loss="mse")
model.fit(X_train,Y_train,epochs=100)

jb.dump(model,"cars_ai.pkl")
print("Training is completed")

test_result=model.predict(X_test)