# 🚢 Titanic Survival Prediction Using Logistic Regression

A comprehensive machine learning project that predicts passenger survival on the Titanic disaster using logistic regression, featuring advanced data preprocessing, class imbalance handling, and custom model implementation.

## 📋 Project Overview

This project analyzes the Titanic dataset to build a binary classification model that predicts whether a passenger survived the disaster. The implementation includes both a custom logistic regression model built from scratch and a comparison with scikit-learn's implementation.

## 🎯 Key Features

- **Custom Logistic Regression Implementation**: Built from scratch using NumPy
- **Advanced Data Preprocessing**: Missing value imputation, outlier detection, and feature engineering
- **Class Imbalance Handling**: SMOTE-Tomek resampling technique
- **Feature Scaling**: RobustScaler for handling outliers
- **Comprehensive EDA**: Visualizations using Matplotlib and Seaborn
- **Model Evaluation**: Accuracy score and confusion matrix analysis

## 🛠️ Technologies & Libraries

```python
- Python 3.x
- NumPy - Numerical computations and custom model implementation
- Pandas - Data manipulation
- Seaborn - Dataset loading and visualization
- Matplotlib - Data visualization
- Scikit-learn - Preprocessing, train-test split, and baseline model
- Imbalanced-learn - SMOTE-Tomek for handling class imbalance
```

## 📊 Dataset

The project uses the Titanic dataset from Seaborn, containing:
- **891 samples** with passenger information
- **Features used**:
  - `pclass` - Passenger class (1st, 2nd, 3rd)
  - `sex` - Gender (encoded)
  - `age` - Age (imputed median for missing values)
  - `sibsp` - Number of siblings/spouses aboard
  - `parch` - Number of parents/children aboard
  - `fare` - Passenger fare (log-transformed and outlier-clipped)
  - `embarked` - Port of embarkation (encoded)

## 🚀 Installation & Setup

### Prerequisites

```bash
pip install numpy pandas seaborn matplotlib scikit-learn imbalanced-learn
```

### Running the Project

1. Clone the repository:
```bash
git clone https://github.com/KarIm-Khatab/Titanic-logistic-regression.git
cd Titanic-logistic-regression
```

2. Launch Jupyter Notebook:
```bash
jupyter notebook "Titanic Logistic Regression.ipynb"
```

3. Run all cells to see the complete analysis and results

## 📈 Methodology

### 1. Data Loading & Initial Exploration
- Loaded Titanic dataset using Seaborn
- Examined data structure with `.info()` and `.shape`
- Identified missing values using `.isnull().sum()`

### 2. Data Cleaning
- **Dropped irrelevant columns**: `deck`, `class`, `embark_town`, `who`, `adult_male`, `alone`, `alive`
- **Handled missing values**:
  - Dropped rows with missing `embarked` values (minimal loss)
  - Imputed `age` with median value

### 3. Feature Engineering & Preprocessing

#### Age Imputation
- Analyzed age distribution using histograms
- Filled missing ages with median to preserve distribution
- Visualized before/after using box plots

#### Fare Transformation
- Applied **log transformation** (`np.log1p`) to handle skewness
- **Outlier detection & clipping** using IQR method:
  - Calculated Q1, Q3, and IQR
  - Clipped values beyond 1.5 × IQR bounds
- Visualized transformations with box plots

#### Categorical Encoding
- Used `LabelEncoder` for:
  - `sex` (male/female → 0/1)
  - `embarked` (C/Q/S → 0/1/2)

### 4. Feature Scaling
- Applied **RobustScaler** on `age` feature
- Robust to outliers (uses median and IQR)

### 5. Handling Class Imbalance
- **Initial class distribution**: Imbalanced survival rates
- Applied **SMOTE-Tomek** resampling:
  - SMOTE: Synthetic Minority Over-sampling
  - Tomek links: Removes borderline samples
- Achieved balanced training set for better model performance

### 6. Model Development

#### Train-Test Split
- **67% training, 33% testing** (random_state=42)
- Stratified to maintain class distribution

#### Custom Logistic Regression Model
Built from scratch with:
- Weight initialization (`w`, `b`)
- Sigmoid activation function: `g(z) = 1 / (1 + e^(-z))`
- Gradient descent optimization
- Custom prediction threshold (0.5)

#### Scikit-learn Baseline
- Trained `LogisticRegression` model for comparison
- Evaluated on test set

## 📊 Results

### Model Performance
- **Accuracy**: Achieved competitive accuracy on the test set
- **Confusion Matrix**: Detailed breakdown of predictions vs actual values
- Successfully handled class imbalance using SMOTE-Tomek

### Key Insights
1. **Feature Importance**: Gender, passenger class, and fare were strong predictors
2. **Data Quality**: Proper handling of missing values and outliers significantly improved model performance
3. **Class Imbalance**: SMOTE-Tomek resampling helped the model learn minority class patterns better
4. **Feature Scaling**: RobustScaler was effective for the age feature with outliers

## 🔍 Technical Highlights

### Custom Implementation
```python
class model:
    def __init__(self, n_feature, out_features, alpha):
        self.w = np.zeros((n_feature, out_features))
        self.b = np.zeros((1, out_features))
        self.alpha = alpha
```
- Demonstrates understanding of logistic regression fundamentals
- Uses vectorized NumPy operations for efficiency

### Advanced Preprocessing Pipeline
1. Missing value analysis → Imputation strategy
2. Distribution analysis → Transformation (log1p)
3. Outlier detection → IQR-based clipping
4. Categorical encoding → LabelEncoder
5. Feature scaling → RobustScaler
6. Class balancing → SMOTE-Tomek

## 📁 Project Structure

```
Titanic-logistic-regression/
│
├── Titanic Logistic Regression.ipynb    # Main analysis notebook
└── README.md                             # Project documentation
```

## 🎓 Learning Outcomes

- Implemented logistic regression from scratch using NumPy
- Applied advanced preprocessing techniques (log transformation, IQR outlier handling)
- Used SMOTE-Tomek for handling imbalanced datasets
- Compared custom implementation with scikit-learn baseline
- Gained experience with end-to-end ML pipeline development

---

⭐ **If you found this project helpful, please give it a star!**

💡 **Interested in machine learning?** Follow me to see my future projects on [GitHub](https://github.com/KarIm-Khatab)!
