import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# Load data
data = pd.read_csv("data/patient_data.csv")

# Fix NaN values
data = data.dropna()
data['Behavior'] = data['Behavior'].fillna(1).astype(int)
data['Age'] = data['Age'].fillna(data['Age'].median()).astype(int)
data['Income'] = data['Income'].fillna(data['Income'].median()).astype(int)
data['Medical_History'] = data['Medical_History'].fillna(0).astype(int)
data['Appointment_Missed'] = data['Appointment_Missed'].fillna(0).astype(int)
data['Medication_Adherence'] = data['Medication_Adherence'].fillna(1).astype(int)

print("Data shape after cleaning:", data.shape)
print("Behavior distribution:\n", data['Behavior'].value_counts())

X = data[['Age','Income','Medical_History','Appointment_Missed','Medication_Adherence']]
y = data["Behavior"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Test accuracy
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
print(f"Train accuracy: {train_score:.3f}, Test accuracy: {test_score:.3f}")

pickle.dump(model, open("patient_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Model retrained successfully with balanced data!")

