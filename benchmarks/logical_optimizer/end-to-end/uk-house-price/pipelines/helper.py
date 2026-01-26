import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import ElasticNet,  Ridge
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import skrub


from sklearn.base import BaseEstimator, TransformerMixin
class TargetEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.global_mean_ = y.mean()
        tmp = pd.concat([X, y], axis=1)
        self.cols = X.columns
        self.means = {}
        for col in self.cols:
            self.means[col] = tmp.groupby(col)[tmp.columns[-1]].mean()
        return self

    def transform(self, X):
        X_out = X.copy()
        for col in self.cols:
            X_out[col] = X_out[col].map(self.means[col]).fillna(self.global_mean_)
        return X_out

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self):
        return self.cols


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode categorical variables by their frequency in the dataset"""
    def fit(self, X, y=None):
        self.cols = X.columns
        self.freqs = {}
        for col in self.cols:
            self.freqs[col] = X[col].value_counts().to_dict()
        return self

    def transform(self, X):
        X_out = X.copy()
        for col in self.cols:
            X_out[col] = X_out[col].map(self.freqs[col]).fillna(0)
        return X_out

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

    def get_feature_names_out(self):
        return [f"{col}_freq" for col in self.cols]


def pre_process_1(X, y, intra_op = False):
    date = X["Date of Transfer"].skb.apply_func(pd.to_datetime)
    X = X.assign(
        year=date.dt.year, 
        month=date.dt.month, 
        day=date.dt.day, 
        dayofweek=date.dt.dayofweek, 
        hour=date.dt.hour)
    X = X.assign(
        month_sin=(date.dt.month * (2 * np.pi / 12)).apply(np.sin),
        month_cos=(date.dt.month * (2 * np.pi / 12)).apply(np.cos),
        day_sin=(date.dt.day * (2 * np.pi / 30)).apply(np.sin),
        day_cos=(date.dt.day * (2 * np.pi / 30)).apply(np.cos),
        dayofweek_sin=(date.dt.dayofweek * (2 * np.pi / 7)).apply(np.sin),
        dayofweek_cos=(date.dt.dayofweek * (2 * np.pi / 7)).apply(np.cos),
        hour_sin=(date.dt.hour * (2 * np.pi / 24)).apply(np.sin),
        hour_cos=(date.dt.hour * (2 * np.pi / 24)).apply(np.cos),
    )
    X = X.drop([
        "Date of Transfer", 
        'Duration', 
        'Transaction unique identifier', 
        'PPDCategory Type', 
        'Record Status - monthly file only'], axis=1)

    cat_selector = skrub.selectors.filter(lambda col: col.dtype == "object")
    X_cat = X.skb.select(cat_selector)
    X_cat_enc = X_cat.skb.apply(skrub.StringEncoder())
    num_selector = skrub.selectors.filter(lambda col: col.dtype != "object")

    X_te = X[["District", "County", "Town"]].skb.apply(TargetEncoder(), y=y)
    X_te = X_te.rename(columns={"District": "district_te", "County": "county_te", "Town": "town_te"})
    X_num = X.skb.select(num_selector)
    X_num = X_num.skb.concat([X_te], axis=1)

    X_num_scaled = X_num.skb.apply(StandardScaler())
    X_vec = X_num_scaled.skb.concat([X_cat_enc], axis=1)
    return X_vec

def pre_process_2(X, intra_op = False):
    X_enc = X.skb.apply(skrub.TableVectorizer(n_jobs=-1 if intra_op else 1,
            high_cardinality=skrub.StringEncoder(), 
            low_cardinality=OneHotEncoder(drop='if_binary', dtype='float32', handle_unknown='ignore', sparse_output=False))
        )
    # Scaling is necessary for ElasticNet and Ridge (converge quick and fast)
    X_vec = X_enc.skb.apply(StandardScaler())
    return X_vec

def pre_process_3(X, y, intra_op = False):
    """Frequency encoding + date features + target encoding for location"""
    # Date feature engineering
    date = X["Date of Transfer"].skb.apply_func(pd.to_datetime)
    X = X.assign(
        year=date.dt.year,
        month=date.dt.month,
        quarter=date.dt.quarter,
        dayofyear=date.dt.dayofyear,
        dayofweek=date.dt.dayofweek,
        is_weekend=(date.dt.dayofweek >= 5).astype(int),
        days_since_1995=(date - pd.Timestamp('1995-01-01')).dt.days
    )
    
    # Drop columns we don't need
    X = X.drop([
        "Date of Transfer",
        'Transaction unique identifier',
        'PPDCategory Type',
        'Record Status - monthly file only'], axis=1)
    
    # Frequency encoding for categoricals
    cat_cols = ["Property Type", "Old/New", "Duration", "Town", "District", "County"]
    X_freq = X[cat_cols].skb.apply(FrequencyEncoder())
    X_freq = X_freq.rename(columns={col: f"{col}_freq" for col in cat_cols})
    
    # Target encoding for location features only
    X_te = X[["District", "County", "Town"]].skb.apply(TargetEncoder(), y=y)
    X_te = X_te.rename(columns={"District": "district_te", "County": "county_te", "Town": "town_te"})
    
    # One-hot encode low cardinality categoricals
    X_ohe = X[["Property Type", "Old/New", "Duration"]].skb.apply(
        OneHotEncoder(drop='if_binary', dtype='float32', handle_unknown='ignore', sparse_output=False)
    )
    
    # Combine all features
    X_combined = X_freq.skb.concat([X_te], axis=1).skb.concat([X_ohe], axis=1)
    
    # Scale all features
    X_vec = X_combined.skb.apply(StandardScaler())
    return X_vec

def pre_process_4(X, y, intra_op = False):
    """Minimal preprocessing: only essential features with mixed encoding strategies"""
    # Simple date features
    date = X["Date of Transfer"].skb.apply_func(pd.to_datetime)
    X = X.assign(
        year=date.dt.year,
        month=date.dt.month,
        quarter=date.dt.quarter,
        days_since_1995=(date - pd.Timestamp('1995-01-01')).dt.days
    )
    
    # Drop unnecessary columns
    X = X.drop([
        "Date of Transfer",
        'Duration',
        'Transaction unique identifier',
        'PPDCategory Type',
        'Record Status - monthly file only'], axis=1)
    
    # Target encode all location features
    location_cols = ["Town", "District", "County"]
    X_te = X[location_cols].skb.apply(TargetEncoder(), y=y)
    X_te = X_te.rename(columns={col: f"{col.lower()}_te" for col in location_cols})
    
    # String encode high cardinality categoricals (location)
    X_str_enc = X[location_cols].skb.apply(skrub.StringEncoder())
    X_str_enc = X_str_enc.rename(columns={col: f"{col.lower()}_str" for col in location_cols})
    
    # One-hot encode low cardinality features
    X_ohe = X[["Property Type", "Old/New"]].skb.apply(
        OneHotEncoder(drop='if_binary', dtype='float32', handle_unknown='ignore', sparse_output=False)
    )
    
    # Get numeric features (date-derived)
    num_selector = skrub.selectors.filter(lambda col: col.dtype != "object")
    X_num = X.skb.select(num_selector)
    
    # Combine: numeric + target encoded + string encoded + one-hot
    X_combined = X_num.skb.concat([X_te], axis=1).skb.concat([X_str_enc], axis=1).skb.concat([X_ohe], axis=1)
    
    # Scale all features
    X_vec = X_combined.skb.apply(StandardScaler())
    return X_vec

models = {
    "Ridge": Ridge(random_state=42),
    "XGBoost": XGBRegressor(random_state=42),
    "LightGBM": LGBMRegressor(random_state=42),
    "ElasticNet": ElasticNet(random_state=42),
}

def get_pipeline(file: str, pre_process: int, model: str, intra_op = True):
    df = skrub.as_data_op(file).skb.apply_func(pd.read_csv).skb.subsample(n=1000)
    df = df.rename(columns={"Town/City": "Town"}, inplace=False)
    y = df["Price"].skb.mark_as_y()
    X = df.drop("Price", axis=1).skb.mark_as_X()
    if pre_process == 1:
        X = pre_process_1(X, y, intra_op)
    elif pre_process == 2:
        X = pre_process_2(X, intra_op)
    elif pre_process == 3:
        X = pre_process_3(X, y, intra_op)
    elif pre_process == 4:
        X = pre_process_4(X, y, intra_op)
    else:
        raise ValueError(f"Invalid pre-processing step: {pre_process}")

    model = models[model]
    return X.skb.apply(model, y=y)

