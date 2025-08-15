#Importing the libraries 
import pandas as  pd 
import numpy as np 
import matplotlib.pyplot as plt 


#Importing the dataset 
dataset = pd.read_csv ('diabetes.csv')

#Shape of data
print(f"Shape of data (rows , columns ): {dataset.shape}")

#Description -> statistical measures of data
print("\n Statistical summary of the dataset: ")
print(dataset.describe ())


# Display the number of samples per class (column 60 is the target variable) with 1 --> Diabetic  And   0 ---> Healthy
print("\n Class distribution (target variable):")
print(dataset.iloc[:, 8].value_counts())
#With percentage 
print(dataset.iloc[:, 8].value_counts(normalize=True) * 100)


# Calculate and display the mean of each feature grouped by the target class (column 8)
print("\n Mean values of features grouped by class:")
print(dataset.groupby(dataset.iloc[:,8]).mean())


# Plot histograms for all numerical features to visualize distributions
dataset.hist(figsize=(12, 10))
plt.tight_layout()
plt.show()

# Scatter plot to visualize relationship between Glucose and BMI by class
plt.scatter(dataset['Glucose'], dataset['BMI'], c=dataset['Outcome'], cmap='coolwarm', edgecolors='k')
plt.xlabel('Glucose')
plt.ylabel('BMI')
plt.title('Glucose vs BMI by Outcome')
plt.show()

# Scatter plot to visualize relationship between BloodPressure and Insulin by class
plt.scatter(dataset['BloodPressure'], dataset['Insulin'], c= dataset['Outcome'], cmap= 'coolwarm', edgecolors='k')
plt.xlabel('BloodPressure')
plt.ylabel ('Insulin')
plt.title ('BloodPressure vs Insulin')
plt.show ()