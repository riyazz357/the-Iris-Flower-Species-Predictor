import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# --- 1. Caching the Data and Model ---

# Use st.cache_data for functions that return "data" (dataframes, dicts, etc.)
# This function will only run ONCE, and its result will be stored.
@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = iris.target
    target_names = dict(enumerate(iris.target_names))
    return df, target_names

# Use st.cache_resource for functions that return "resources" (ml models, db connections)
# This function will also only run ONCE.
@st.cache_resource
def train_model(df):
    X = df.drop('species', axis=1)
    y = df['species']
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

# Load the data and train the model (this will use the cache)
df, target_names = load_data()
model = train_model(df)

# --- 2. The Main App UI ---

# Set the page title and a main header
st.title("🌸 Iris Flower Species Predictor")
st.write("This app predicts the species of an Iris flower based on its features.")

# Display an image of the Iris species
# Found from: https://www.researchgate.net/figure/Well-known-iris-data-2-setosa-versicolor-virginica-U-Maps-shown-as_fig2_221239468
st.image("https://www.researchgate.net/publication/221239468/figure/fig2/AS:305553817333762@1449861058315/Well-known-iris-data-2-setosa-versicolor-virginica-U-Maps-shown-as.png",
         caption="The three Iris species: Setosa, Versicolor, and Virginica")

# --- 3. The Sidebar for User Input ---

st.sidebar.header("Input Your Flower's Features:")

# We use the min/max/mean of the dataset as defaults
def user_input_features():
    sepal_length = st.sidebar.slider('Sepal length (cm)', 
                                     float(df['sepal length (cm)'].min()), 
                                     float(df['sepal length (cm)'].max()), 
                                     float(df['sepal length (cm)'].mean()))
    
    sepal_width = st.sidebar.slider('Sepal width (cm)', 
                                    float(df['sepal width (cm)'].min()), 
                                    float(df['sepal width (cm)'].max()), 
                                    float(df['sepal width (cm)'].mean()))
    
    petal_length = st.sidebar.slider('Petal length (cm)', 
                                     float(df['petal length (cm)'].min()), 
                                     float(df['petal length (cm)'].max()), 
                                     float(df['petal length (cm)'].mean()))
    
    petal_width = st.sidebar.slider('Petal width (cm)', 
                                    float(df['petal width (cm)'].min()), 
                                    float(df['petal width (cm)'].max()), 
                                    float(df['petal width (cm)'].mean()))

    # Store the inputs in a dictionary
    data = {'sepal length (cm)': sepal_length,
            'sepal width (cm)': sepal_width,
            'petal length (cm)': petal_length,
            'petal width (cm)': petal_width}
    
    # Convert the dictionary to a pandas DataFrame
    features_df = pd.DataFrame(data, index=[0])
    return features_df

# Get the user's input
input_df = user_input_features()

# --- 4. Displaying the Input and Making Predictions ---

# Show the user's input
st.subheader('Your Input Parameters:')
st.dataframe(input_df)

# Add a button to trigger the prediction
if st.button('Predict'):
    # Make the prediction
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)
    
    # Get the species name from the target_names dictionary
    predicted_species = target_names[prediction[0]]
    
    # Display the prediction
    st.success(f"**Predicted Species: {predicted_species}**")
    
    # Display the prediction probability
    st.subheader('Prediction Probability:')
    proba_df = pd.DataFrame(prediction_proba, columns=target_names.values())
    st.dataframe(proba_df)

# --- 5. (Bonus) Expander for More Info ---
with st.expander("Show the raw Iris dataset"):
    st.dataframe(df)