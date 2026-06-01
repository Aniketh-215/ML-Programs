import joblib as jb
knn_model = jb.load('knn_model.pkl')
result = knn_model.predict([[25, 1, 3, 170]])
print("Result=",result)