import joblib
import numpy as np
model = joblib.load("ai_model.pkl")
result=model.predict(np.array([[22,1,2,175]]))
print("result=",result)
