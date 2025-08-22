🏡 House Price Prediction
📌 Project Overview

Predicting house prices manually based on features like area, number of rooms, and location can be inconsistent and inaccurate.
This project uses Machine Learning (Regression Models) to estimate house prices more reliably by analyzing housing features such as size, location, number of bathrooms, and square footage.

📊 Dataset

Source: House_Data.csv

Features:

location – Area where the house is located

size – Number of bedrooms (BHK)

total_sqft – Total area of the property

bath – Number of bathrooms

balcony – Number of balconies

Target: price (in lakhs)

🛠️ Steps in the Notebook

Importing Libraries
Used numpy, pandas, matplotlib for analysis and visualization.

Data Preprocessing

Dropped unnecessary columns (area_type, availability, society).

Handled missing values by filling with median or dropping rows.

Cleaned location column and grouped rare locations into "other" for better balance.

Feature Engineering

Created price_per_sqft feature.

Converted size into numeric BHK values.

Handled outliers (extreme values for sqft per BHK, bathrooms, etc.).

Model Building

Applied Linear Regression.

Split data into training and testing sets.

Model Evaluation

Compared models using R² score, Mean Squared Error (MSE), Root Mean Squared Error(RMSE).

Selected the best performing model.

🚀 Results

The final model can predict house prices with good accuracy.

Linear Regression  gave stable results.

Outlier removal significantly improved predictions.

📦 Requirements

To run this notebook, install the following dependencies:

pip install numpy pandas matplotlib scikit-learn

▶️ How to Run

Clone this repository or download the notebook.

Place House_Data.csv in the same directory.

Open Jupyter Notebook and run:

jupyter notebook "House Price Prediction.ipynb"

📈 Future Improvements

Add more advanced models like Random Forest, XGBoost, or Neural Networks.

Deploy the model using Streamlit/Flask for real-world use.

Improve feature engineering by including amenities, distance to city center, etc.

👨‍💻 Author

Harshit Kumar Shivam
BSc in Computer Science & Data Analytics, IIT Patna
