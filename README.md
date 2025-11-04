# 🌸 Iris Flower Species Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io/)

This project is a simple web application built with Streamlit that predicts the species of an Iris flower (**Setosa**, **Versicolor**, or **Virginica**) based on user-provided features.

The user can adjust four sliders corresponding to:
* Sepal Length (cm)
* Sepal Width (cm)
* Petal Length (cm)
* Petal Width (cm)

The app uses a pre-trained **Random Forest classifier** (from Scikit-learn) to make a prediction in real-time.


## 🚀 How to Run

Follow these instructions to get the project running on your local machine.

### 1. Prerequisites

* Python 3.8+
* `pip` (Python package installer)

### 2. Create a `requirements.txt` file

Create a file named `requirements.txt` in the same directory as your app (`iris_app.py`) and add the following lines:

```txt
streamlit
pandas
scikit-learn

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate

pip install -r requirements.txt

streamlit run iris.py