import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn import metrics
from sklearn.linear_model import LinearRegression
import sklearn.model_selection 
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.metrics import r2_score, mean_squared_error

file_location = "/Users/sam/Desktop/ML wavepredictor project/Coastal Data System - Waves (Mooloolaba) 01-2017 to 06 - 2019.csv"

data_set = pd.read_csv(file_location)
data_set.replace([-99.9, -99.90, -99.900], pd.NA, inplace=True)
data_set.dropna(inplace=True)

print(data_set.head())



def height_vs_period(data_set):
    plt.scatter(data_set['Tp'], data_set['Hs'],s=10)
    plt.xlabel('Peak energy (Tp)')
    plt.ylabel('Significant Wave Height (Hs)')
    plt.title('Hs vs Tp')
    plt.tight_layout()
    plt.grid(True)
    plt.xlim(0, 20)   
    plt.ylim(0, 6)    
    plt.show()

def height_vs_0upcross(data_set):
    plt.scatter(data_set['Tz'], data_set['Hs'],s=10)
    plt.xlabel('0 upcrossing wave period (Tz)')
    plt.ylabel('Significant Wave Height (Hs)')
    plt.title('Hs vs Tz')
    plt.tight_layout()
    plt.grid(True)
    plt.xlim(0, 20)   
    plt.ylim(0, 6)    
    plt.show()

def Sea_tempVSHeight(data_set):
    plt.scatter(data_set['SST'], data_set['Hs'],s=10)
    plt.xlabel('average sea temprature')
    plt.ylabel('Significant Wave Height (Hs)')
    plt.title('Hs vs SST')
    plt.tight_layout()
    plt.grid(True)
    #plt.xlim()   
    #plt.ylim()    
    plt.show()

def hyp_one(data_set):
    from scipy.stats import pearsonr

    data_set["SST"] = pd.to_numeric(data_set["SST"], errors="coerce")
    data_set["Hs"] = pd.to_numeric(data_set["Hs"], errors="coerce")

    # Drop any rows that failed conversion
    data_set.dropna(subset=["SST", "Hs"], inplace=True)

    # Extract variables
    hs = data_set["Hs"]
    sst = data_set["SST"]

    # Pearson correlation test
    corr, p_value = pearsonr(sst, hs)

    print("Correlation (Hs vs SST):", corr)
    print("p-value:", p_value)

    if p_value < 0.05:
        print("Result: Significant relationship (reject null hypothesis)")
    else:
        print("Result: No significant relationship (fail to reject null hypothesis)")



def linear_regression(data_set):

   

    


    y = data_set.Hs
    x = data_set[["Tp","Tz","Hmax","Peak Direction","SST"]]

    x_train, x_test, y_train, y_test = sklearn.model_selection.train_test_split(x,y)

    lin_reg = LinearRegression().fit(x_train, y_train)


    lin_reg

    lin_reg.coef_

    print("Coefficients:", lin_reg.coef_)

    y_predediction = lin_reg.predict(x_test)
    y_predediction_train = lin_reg.predict(x_train)


    r2_test = r2_score(y_test, y_predediction)
    r2_train = r2_score(y_train, y_predediction_train)

    print("R^2 (test):", r2_test)
    print("R^2 (train):", r2_train)


    mse_test = mean_squared_error(y_test, y_predediction)
    mse_train = mean_squared_error(y_train, y_predediction_train)

    print("mse,prediction:",mse_test)
    print("mse,trainning:",mse_train)

    plt.scatter(range(len(y_predediction)),y_predediction, color='blue')
    plt.scatter(range(len(y_test)), y_test, color='red')
    plt.xlabel("Actual MEDV")
    plt.ylabel("Predicted MEDV")
    plt.title("Actual(Red) vs Predicted MEDV(Blue)")
    plt.show()

    return y_predediction,y_predediction_train



#Sea_tempVSHeight(data_set)
hyp_one(data_set)
#height_vs_period(data_set)
#height_vs_0upcross(data_set)

y_predediction,y_predediction_train = linear_regression(data_set)


"""
# python3 -m venv ~/myenv
# source ~/myenv/bin/activate



from sklearn import pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
import numpy as np


from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import numpy as np

def polynomial_reggression(data_set):
    # Features & target
    y = data_set["Hs"]
    X = data_set[["Tp", "Tz", "Hmax", "Peak Direction", "SST"]]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Polynomial regression pipeline (degree 2)
    poly_model = make_pipeline(PolynomialFeatures(degree=2), LinearRegression())
    poly_model.fit(X_train, y_train)

    # Predictions
    y_pred_poly = poly_model.predict(X_test)
    y_pred_train = poly_model.predict(X_train)

    # Metrics
    r2_test = r2_score(y_test, y_pred_poly)
    r2_train = r2_score(y_train, y_pred_train)
    mse_test = mean_squared_error(y_test, y_pred_poly)
    mse_train = mean_squared_error(y_train, y_pred_train)

    print("R² (test):", r2_test)
    print("R² (train):", r2_train)
    print("MSE (test):", mse_test)
    print("MSE (train):", mse_train)

    # Plot Actual vs Predicted
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred_poly, alpha=0.6, color='blue', s=10, label="Predicted vs Actual")
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label="Perfect Prediction")
    plt.xlabel("Actual Hs")
    plt.ylabel("Predicted Hs")
    plt.title("Polynomial Regression: Actual vs Predicted Hs")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()







#polynomial_reggression(data_set)

"""