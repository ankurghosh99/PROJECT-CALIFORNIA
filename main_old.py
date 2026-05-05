import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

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

housing = strat_train_set.copy()
housing_labels = housing["median_house_value"].copy()
housing_features = housing.drop("median_house_value" , axis = 1)

num_columns_name = housing_features.drop("ocean_proximity" , axis = 1).columns.tolist()
cat_columns_name = ["ocean_proximity"]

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

housing_prepared = full_pipeline.fit_transform(housing_features)


# Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared , housing_labels)
lin_pred = lin_reg.predict(housing_prepared)

#lin_rmse = root_mean_squared_error(housing_labels , lin_pred)
lin_rmses = -cross_val_score(lin_reg , housing_prepared , housing_labels , scoring= "neg_root_mean_squared_error" , cv = 10)
print(pd.Series(lin_rmses).describe())


# Decision Tree Regressor
dec_reg = DecisionTreeRegressor()
dec_reg.fit(housing_prepared , housing_labels)
dec_pred = dec_reg.predict(housing_prepared)

#dec_rmse = root_mean_squared_error(housing_labels , dec_pred)
dec_rmses = -cross_val_score(dec_reg , housing_prepared , housing_labels , scoring= "neg_root_mean_squared_error" , cv = 10)
print(pd.Series(dec_rmses).describe())


# Random Forest Regressor
ran_reg = RandomForestRegressor()
ran_reg.fit(housing_prepared , housing_labels)
ran_pred = ran_reg.predict(housing_prepared)

#ran_rmse = root_mean_squared_error(housing_labels , ran_pred)
ran_rmses = -cross_val_score(ran_reg , housing_prepared , housing_labels , scoring= "neg_root_mean_squared_error" , cv = 10)
print(pd.Series(ran_rmses).describe())
