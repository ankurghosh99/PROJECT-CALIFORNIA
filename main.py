import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_columns_name , cat_columns_name):
    num_pipeline = Pipeline([
        ('imputer' , SimpleImputer(strategy="median")),
        ('std_scaler' , StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("one_hot" , OneHotEncoder(handle_unknown= "ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num" , num_pipeline , num_columns_name),
        ("cat" , cat_pipeline , cat_columns_name)
    ])

    return full_pipeline

if not os.path.exists(MODEL_FILE):
    df = pd.read_csv("housing-Copy1.csv")

    df["income_cat"] = pd.cut(df["median_income"] ,
                            bins = [0 , 1.5 , 3 , 4.5 , 6 , np.inf] , 
                            labels=[1,2,3,4,5])

    split = StratifiedShuffleSplit(n_splits= 1 , test_size= 0.2 , random_state= 42)
    for train_index , test_index in split.split(df , df["income_cat"]):
        strat_train_set = df.loc[train_index]
        strat_test_set = df.loc[test_index]

    for sett in (strat_train_set , strat_test_set):
        sett.drop("income_cat" , axis = 1 , inplace = True)
    
    housed = strat_test_set.copy()
    housed.to_csv("input.csv" , index = False)

    housing = strat_train_set.copy()
    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value" , axis = 1)

    num_columns_name = housing_features.drop("ocean_proximity" , axis = 1).columns.tolist()
    cat_columns_name = ["ocean_proximity"]

    pipeline = build_pipeline(num_columns_name , cat_columns_name)
    housing_prepared = pipeline.fit_transform(housing_features)
    

    model = RandomForestRegressor()
    model.fit(housing_prepared , housing_labels)
    joblib.dump(model , MODEL_FILE)
    joblib.dump(pipeline , PIPELINE_FILE)
    print("Model and Pipeline has been saved")
else:
    print("Model and Pipeline already exists , lets predict")
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("input.csv")
    input_features = input_data.drop("median_house_value" , axis = 1)
    input_labels = input_data["median_house_value"].copy()
    input_prepared = pipeline.transform(input_features)
    input_pred = model.predict(input_prepared)

    result_df = pd.DataFrame({
        "Actual_price" : input_labels,
        "Predicted_price" : input_pred 
    })
    result_df.to_csv("Comp_Output.csv" , index = False)
    print("Prediction has been done and saved in Comp_Output.csv")

