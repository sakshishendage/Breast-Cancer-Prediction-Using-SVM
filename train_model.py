import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

#Load dataset
df=pd.read_csv('breast_cancer.csv')
df=df.dropna()

#Features selection
X=df[
        ['mean radius',
         'mean texture',
         'mean perimeter',
         'mean area',
         'mean smoothness',
         'mean compactness',
         'mean concavity',
         'mean concave points',
         'mean symmetry',
         'mean fractal dimension',
         'radius error',
         'texture error',
         'perimeter error',
         'area error',
         'smoothness error',
         'compactness error',
         'concavity error',
         'concave points error',
         'symmetry error',
         'fractal dimension error',
         'worst radius',
         'worst texture',
         'worst perimeter',
         'worst area',
         'worst smoothness',
         'worst compactness',
         'worst concavity',
         'worst concave points',
         'worst symmetry',
         'worst fractal dimension'
         ]
]
y=df['target']

#Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#Create SVM model
model = SVC(kernel='linear')

#Train model
model.fit(X_train_scaled, y_train)

#Prediction
y_pred = model.predict(X_test_scaled)

#Evaluation
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)
print(classification_report(y_test, y_pred))

#Save model and scaler
with open("model.pkl", "wb") as file:
    pickle.dump(
        {'model': model,
         'scaler': scaler
         },
        file
    )

print('Model Created Successfully')