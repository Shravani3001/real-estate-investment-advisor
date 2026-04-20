# 🏠 Real Estate Investment Advisor

## 📌 Overview
This project is an end-to-end Machine Learning application designed to help users make informed real estate investment decisions.  
It predicts whether a property is a **good investment** and estimates its **future price after 5 years** using classification and regression models.

---

## 🎯 Problem Statement
Real estate investors often struggle to evaluate property profitability due to multiple influencing factors such as location, amenities, and pricing.  

This project solves that by:
- Classifying whether a property is a **Good Investment**
- Predicting the **Future Price after 5 years**

---

## 🚀 Solution Approach
The project follows a complete ML pipeline:

Data → Preprocessing → Feature Engineering → Model Training → MLflow → Streamlit Deployment


---

## 📊 Features Used

### 🔹 Input Features
- BHK
- Size_in_SqFt
- Age_of_Property
- Public_Transport_Accessibility
- Amenities

### 🔹 Engineered Features
- **Amenities_Count** → Number of amenities available  
- **Good_Investment** → Classification target based on price and property conditions  
- **Adjusted_Growth_Rate** → Feature-based growth logic  
- **Future_Price** → Predicted price after 5 years  

---

## 🤖 Models Used

### 🔹 Classification Models
- Logistic Regression  
- Decision Tree  
- Random Forest  
- Gradient Boosting  
- XGBoost  

### 🔹 Regression Models
- Linear Regression  
- Ridge Regression  
- Decision Tree Regressor  
- Random Forest Regressor  
- XGBoost Regressor  

---

## 📈 Model Evaluation

### 🔹 Classification Metrics
- Accuracy  
- Precision  
- Recall  
- ROC-AUC  

### 🔹 Regression Metrics
- MAE (Mean Absolute Error)  
- RMSE (Root Mean Squared Error)  
- R² Score  

---

## 🧪 Experiment Tracking
- MLflow was used to:
  - Track experiments  
  - Log parameters and metrics  
  - Compare model performance  
  - Register best models  

---

## 🌐 Streamlit Application
A user-friendly web application was built using Streamlit where users can:

- Enter property details  
- Get prediction:
  - ✅ Good Investment or Not  
  - 💰 Estimated Future Price  
- View confidence score and investment strength  

---

## 📊 Business Interpretation
The model indicates that:
- Properties with **more amenities, better transport access, and lower age** tend to be better investments  
- **Price_per_SqFt and Size** are strong indicators of property value  
- Feature engineering (like Amenities_Count) improves prediction quality  

This helps investors identify properties with higher long-term returns.

---

## 🔍 Prediction Explanation
- The classification model evaluates multiple property features to determine investment potential  
- The regression model predicts future price using a **feature-based growth approach**, where better properties grow at higher rates  

---

## ⚠️ Assumptions
- Property prices grow annually with a base growth rate  
- Features like amenities and accessibility influence growth  
- Market conditions are assumed to remain stable  
- Dataset represents real-world housing patterns  

---

## 🚫 Limitations
- External factors (interest rates, inflation, market trends) are not included  
- Future price is based on engineered growth, not historical time-series data  
- Model performance depends on dataset quality  
- No real-time data integration  

---

## 🔮 Future Improvements
- Integrate real-world economic indicators  
- Apply hyperparameter tuning and cross-validation  
- Improve Streamlit UI with advanced visualizations  
- Add geospatial analysis (maps, location intelligence)  
- Deploy on cloud (AWS / Streamlit Cloud)  

---

## 💼 Business Use Cases
- Helps investors identify profitable properties  
- Assists buyers in making data-driven decisions  
- Enables real estate platforms to recommend better listings  
- Supports automation of investment analysis  

---

## 🛠️ Tech Stack
- Python  
- Pandas, NumPy  
- Scikit-learn, XGBoost  
- MLflow  
- Streamlit  

---

## 📁 Project Structure

```bash
real-estate-investment-advisor/
│
├── india_housing_prices.csv
├── real-estate-investment-advisor.ipynb
├── models/
│ ├── regression_model.pkl # Best regression model
│ ├── classification_model.pkl # Best classification model
│ ├── scaler.pkl # Scaler for both
├── streamlit_app.py
├── mlruns/
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## Conclusion

This project demonstrates a complete machine learning workflow from data preprocessing to deployment.
It provides a practical solution for real estate investment analysis using data-driven insights.

---

## Author

**Shravani K**   
