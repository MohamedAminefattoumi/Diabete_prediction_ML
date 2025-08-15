# Diabetes Prediction Model

A comprehensive machine learning project that predicts diabetes based on various health parameters using multiple classification algorithms and hyperparameter tuning.

## 🎯 Project Overview

This project implements a diabetes prediction system using the Pima Indians Diabetes Database. It employs multiple machine learning algorithms including Random Forest, Support Vector Machine (SVM), XGBoost, K-Nearest Neighbors, and Naive Bayes to predict whether a person has diabetes based on medical features.

## ✨ Features

- **Multiple ML Algorithms**: Implements 5 different classification algorithms
- **Hyperparameter Tuning**: Uses GridSearchCV with 10-fold cross-validation
- **Data Preprocessing**: Includes StandardScaler for feature normalization
- **Model Evaluation**: Comprehensive evaluation metrics (accuracy, classification report, confusion matrix)
- **Data Visualization**: Exploratory data analysis with matplotlib
- **Model Persistence**: Saves the best performing model for future use

## 🏗️ Project Structure

```
Diabet_predicting/
├── main.py                          # Main training and evaluation script
├── Diabete_dataset_overview.py      # Data exploration and visualization
├── diabetes.csv                     # Dataset (Pima Indians Diabetes Database)
├── best_model.pkl                  # Trained and saved best model
└── README.md                       # This file
```

## 📊 Dataset Information

The dataset contains 768 samples with 8 features and 1 target variable:

**Features:**
- `Pregnancies`: Number of times pregnant
- `Glucose`: Plasma glucose concentration (mg/dL)
- `BloodPressure`: Diastolic blood pressure (mm Hg)
- `SkinThickness`: Triceps skin fold thickness (mm)
- `Insulin`: 2-Hour serum insulin (mu U/ml)
- `BMI`: Body mass index (weight in kg/(height in m)²)
- `DiabetesPedigreeFunction`: Diabetes pedigree function
- `Age`: Age in years

**Target:**
- `Outcome`: 0 (non-diabetic) or 1 (diabetic)

## 🚀 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/diabetes-prediction.git
   cd diabetes-prediction
   ```

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 📖 Usage

### 1. Data Exploration
Run the data overview script to explore the dataset:
```bash
python Diabete_dataset_overview.py
```

This will display:
- Dataset shape and statistical summary
- Class distribution
- Feature distributions by class
- Visualizations (histograms and scatter plots)

### 2. Model Training
Train the models and find the best one:
```bash
python main.py
```

This script will:
- Load and preprocess the data
- Train multiple models with hyperparameter tuning
- Select the best performing model
- Save the best model as `best_model.pkl`
- Display evaluation metrics

## 🔧 Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms and utilities
- **xgboost**: Gradient boosting framework
- **matplotlib**: Data visualization
- **joblib**: Model persistence

## 📈 Model Performance

The project evaluates models using:
- **Accuracy Score**: Overall prediction accuracy
- **Classification Report**: Precision, recall, and F1-score for each class
- **Confusion Matrix**: True positive, false positive, true negative, false negative counts

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset Source**: Pima Indians Diabetes Database from UCI Machine Learning Repository
- **Algorithms**: scikit-learn, XGBoost libraries
- **Community**: Open source machine learning community

## 📞 Contact

If you have any questions or suggestions, please feel free to open an issue or contact me.

---

**Note**: This project is for educational and research purposes. The predictions should not be used as a substitute for professional medical advice.
