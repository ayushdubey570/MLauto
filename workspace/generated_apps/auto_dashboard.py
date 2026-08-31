import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import collections

st.set_page_config(layout="wide")
st.title("Automated Classification Model Builder")
st.write("This app trains a LightGBM classification model on your data. You can select the target variable, tune hyperparameters, and make live predictions.")

# --- 1. Data Loading and Initial Setup ---
@st.cache_data
def load_data(path):
    """Loads data and drops rows with missing values."""
    df = pd.read_csv(path)
    df.dropna(inplace=True)
    return df

try:
    df = load_data('workspace/clean_data/cleaned_dataset.csv')
except FileNotFoundError:
    st.error("Error: The dataset file 'workspace/clean_data/cleaned_dataset.csv' was not found.")
    st.info("Please ensure the dataset is placed in the correct directory and the path is correct.")
    st.stop()

# --- 2. User Input for Target Variable ---
st.sidebar.header("1. Select Target Variable")
# Identify potential categorical columns for classification
potential_targets = [col for col in df.columns if df[col].dtype == 'object' and df[col].nunique() < 10]
if not potential_targets:
    st.warning("No suitable categorical target variables found. Please check your dataset.")
    st.stop()

# Default to 'Churn' if it exists, otherwise the first potential target
default_target_index = potential_targets.index('Churn') if 'Churn' in potential_targets else 0
target_variable = st.sidebar.selectbox(
    "What do you want to predict?",
    options=potential_targets,
    index=default_target_index
)

# --- 3. Data Preprocessing (MANDATORY) ---
# Create a copy for encoding to keep the original df for display and user inputs
df_encoded = df.copy()

# Dictionary to store the fitted label encoders for each categorical column
label_encoders = collections.defaultdict(LabelEncoder)

# Iterate over each column and apply LabelEncoder to object types
for col in df_encoded.columns:
    if df_encoded[col].dtype == 'object':
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col])
        label_encoders[col] = le

# Define features (X) and target (y) from the encoded dataframe
X = df_encoded.drop(columns=[target_variable])
y = df_encoded[target_variable]

# --- 4. Sidebar for Hyperparameter Tuning ---
st.sidebar.header("2. Model Hyperparameters")

st.sidebar.info("`n_estimators`: The total number of decision trees to build. More trees can improve accuracy but also increase training time.")
n_estimators = st.sidebar.slider("Number of Estimators", 50, 500, 100, 10)

st.sidebar.info("`max_depth`: The maximum depth of each decision tree. Deeper trees can capture more complex patterns but might overfit the data.")
max_depth = st.sidebar.slider("Max Depth", 2, 20, 5, 1)

st.sidebar.info("`learning_rate`: Controls how much each new tree corrects the errors of the previous ones. A smaller value requires more trees but can lead to better generalization.")
learning_rate = st.sidebar.slider("Learning Rate", 0.01, 0.5, 0.1, 0.01)

st.sidebar.info("`num_leaves`: The maximum number of leaves in one tree. A higher value can lead to a more complex model, but also a higher risk of overfitting.")
num_leaves = st.sidebar.slider("Number of Leaves", 20, 100, 31, 1)

# --- 5. Model Training and Evaluation ---
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# Initialize and train the LGBMClassifier model
model = lgb.LGBMClassifier(
    n_estimators=n_estimators,
    max_depth=max_depth,
    learning_rate=learning_rate,
    num_leaves=num_leaves,
    random_state=42
)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# --- 6. Displaying Results in Main App ---
st.header("Model Performance")
col1, col2 = st.columns(2)
with col1:
    st.metric(label="Model Accuracy", value=f"{accuracy:.2%}")
    st.info("""
    **Statistical Justification:** The task is binary classification (predicting churn), and the dataset contains a mix of numeric and numerous categorical features. LGBMClassifier is highly effective for such mixed-type data, efficiently handling categorical variables and capturing complex non-linear relationships to achieve high predictive accuracy.
    """)

if st.checkbox("Show a sample of the preprocessed data"):
    st.write("The following data has been label-encoded for the model.")
    st.write(df_encoded.head())

# --- 7. Visualization ---
st.header("Model Insights")
st.subheader("Feature Importance")
st.write("This chart shows which factors the model considers most important when making a prediction.")

# Create feature importance plot
feature_importances = pd.DataFrame({'feature': X.columns, 'importance': model.feature_importances_})
feature_importances = feature_importances.sort_values('importance', ascending=False).head(20)

fig, ax = plt.subplots(figsize=(10, 8))
sns.barplot(x='importance', y='feature', data=feature_importances, ax=ax, palette='viridis')
ax.set_title('Top 20 Most Important Features')
ax.set_xlabel('Importance Score')
ax.set_ylabel('Feature')
plt.tight_layout()
st.pyplot(fig)

# --- 8. Sidebar for Live Prediction ---
st.sidebar.header("3. Make a Prediction")
st.sidebar.write("Enter customer details to predict churn.")

# Create a dictionary to hold user inputs
user_inputs = {}

# Create input fields for each feature column
for col in X.columns:
    # Use the original (non-encoded) dataframe `df` to get user-friendly options
    if df[col].dtype == 'object':
        options = df[col].unique().tolist()
        user_inputs[col] = st.sidebar.selectbox(f"Select {col}", options=options)
    else:
        # For numeric columns, use number_input
        # CRITICAL: DO NOT set min_value or max_value
        user_inputs[col] = st.sidebar.number_input(f"Enter {col}", value=float(df[col].mean()))

# Prediction button
if st.sidebar.button("Predict"):
    # Create a DataFrame from user inputs
    input_df = pd.DataFrame([user_inputs])

    # --- USER INPUT ALIGNMENT (CRITICAL) ---
    # Apply the exact same fitted LabelEncoders to the user's input
    for col in input_df.columns:
        if col in label_encoders:
            le = label_encoders[col]
            # Get the user's string input
            user_value = input_df[col].iloc[0]
            
            # Handle cases where the user input is not in the original training data
            if user_value not in le.classes_:
                # Option 1: Add the new category to the encoder's classes
                # This is a simple way to avoid errors but might not be robust.
                le.classes_ = np.append(le.classes_, user_value)
            
            # Transform the input
            input_df[col] = le.transform(input_df[col])

    # Ensure column order is the same as in the training data
    input_df = input_df[X.columns]

    # Make prediction
    prediction_encoded = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0]

    # Inverse transform the prediction to get the original string label
    target_le = label_encoders[target_variable]
    prediction_label = target_le.inverse_transform([prediction_encoded])[0]

    st.sidebar.subheader("Prediction Result")
    st.sidebar.success(f"The predicted **{target_variable}** is: **{prediction_label}**")

    # Display prediction probabilities
    st.sidebar.write("Prediction Confidence:")
    proba_df = pd.DataFrame({
        'Category': target_le.classes_,
        'Probability': prediction_proba
    })
    st.sidebar.dataframe(proba_df.style.format({'Probability': '{:.2%}'}))