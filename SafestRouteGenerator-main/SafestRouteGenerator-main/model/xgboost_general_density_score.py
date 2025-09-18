import pandas as pd
import numpy as np
import sys
import os
import time
import xgboost as xgb  # Import the XGBoost library
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import shap  # Ensure shap is imported here
import pickle
import matplotlib.pyplot as plt

# Get the current directory of get preprocessed csv
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)

from utils.data_utils import crash_to_df
from kde_model import get_density_scores

# Load data and preprocess (outside the function)
crash_report_df = crash_to_df('Austin_Crash_Report.csv')
density_scores = get_density_scores()
if crash_report_df is not None and len(crash_report_df) == len(density_scores):
    crash_report_df['density_score'] = density_scores
else:
    print("Warning: Length of crash_report_df and density_scores do not match.")

# Drop irrelevant columns
columns_to_remove = [
    'crash_fatal_fl', 'rpt_block_num', 'rpt_street_name', 'rpt_street_sfx',
    'road_constr_zone_fl', 'sus_serious_injry_cnt', 'nonincap_injry_cnt',
    'poss_injry_cnt', 'non_injry_cnt', 'unkn_injry_cnt', 'tot_injry_cnt',
    'death_cnt', 'units_involved', 'units_involded_count',
    'motor_vehicle_death_count', 'motor_vehicle_serious_injury_count',
    'bicycle_death_count', 'bicycle_serious_injury_count',
    'pedestrian_death_count', 'pedestrian_serious_injury_count',
    'motorcycle_death_count', 'motorcycle_serious_injury_count',
    'other_death_count', 'other_serious_injury_count',
    'micromobility_serious_injury_count', 'micromobility_death_count',
    'Law enforcement fatality count', 'Estimated Maximum Comprehensive Cost',
    'Estimated Total Comprehensive Cost','hour','minute','crash_sev_id','units_involved_count','death_fl','year'
]
crash_report_df.drop(columns=columns_to_remove, inplace=True, errors='ignore')

# Separate features (X) and target (y)
X = crash_report_df.drop('density_score', axis=1)
y = crash_report_df['density_score']

# Identify categorical and numerical features for preprocessing
categorical_features = ['time_of_day']
numerical_features = []
for col in X.columns:
    if col not in categorical_features:
        numerical_features.append(col)

# Create preprocessing pipelines for numerical and categorical features
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocess the training and testing data
X_train_scaled = preprocessor.fit_transform(X_train)
X_test_scaled = preprocessor.transform(X_test)
X_train_scaled = pd.DataFrame(X_train_scaled, columns=preprocessor.get_feature_names_out())
X_test_scaled = pd.DataFrame(X_test_scaled, columns=preprocessor.get_feature_names_out())

def train_predict_xgb_general_density():
    """
    Trains an XGBoost model, predicts density scores, and returns the trained model
    and a DataFrame with relevant columns and the predicted density score for the test set.
    """
    print("\n--- Training and Predicting with XGBoost ---")
    start_time_train_xgb = time.time()
    xgboost_model = xgb.XGBRegressor(objective='reg:squarederror',
                                     n_estimators=100,
                                     learning_rate=0.1,
                                     random_state=42)
    xgboost_model.fit(X_train_scaled, y_train) # Train the XGBoost model
    end_time_train_xgb = time.time()
    runtime_train_xgb = end_time_train_xgb - start_time_train_xgb
    print(f"Training XGBoost Runtime: {runtime_train_xgb:.4f} seconds")

    start_time_predict_xgb = time.time()
    y_pred_xgboost = xgboost_model.predict(X_test_scaled) # Make predictions on the test set
    end_time_predict_xgb = time.time()
    runtime_predict_xgb = end_time_predict_xgb - start_time_predict_xgb
    print(f"Prediction XGBoost Runtime: {runtime_predict_xgb:.4f} seconds")

    predictions_df = pd.DataFrame({'predicted_density_score': y_pred_xgboost}, index=X_test.index)
    predicted_df = pd.merge(crash_report_df.loc[X_test.index].copy(), predictions_df, left_index=True, right_index=True, how='left')

    mse_xgboost = mean_squared_error(y_test, predicted_df['predicted_density_score'])
    rmse_xgboost = np.sqrt(mse_xgboost)
    r2_xgboost = r2_score(y_test, predicted_df['predicted_density_score'])
    mae_xgboost = mean_absolute_error(y_test, predicted_df['predicted_density_score'])

    print("\n--- XGBoost Model Evaluation ---")
    print(f"Root Mean Squared Error (RMSE): {rmse_xgboost:.4f}")
    print(f"Mean Absolute Error (MAE): {mae_xgboost:.4f}")
    print(f"Mean Squared Error (MAE): {mse_xgboost:.4f}")
    print(f"R-squared (R^2): {r2_xgboost:.4f}")

    # Return the trained model and the predictions DataFrame
    columns_to_select = ['density_score', 'predicted_density_score']
    for col in predicted_df.columns:
        if col not in ['density_score', 'predicted_density_score', 'latitude', 'longitude']:
            columns_to_select.append(col)
    return xgboost_model, predicted_df[columns_to_select]

def perform_shap_analysis(model, X_train_scaled, original_feature_names):
    explainer = shap.TreeExplainer(model)

    start_time_shap = time.time()
    shap_values_full = explainer.shap_values(X_train_scaled)
    end_time_shap = time.time()
    runtime_shap = end_time_shap - start_time_shap
    print(f"SHAP Value Calculation Runtime: {runtime_shap:.4f} seconds")

    # Generates SHAP summary plot including latitude and longitude
    print("\n--- SHAP Summary Plot (with latitude and longitude) ---")
    shap.summary_plot(shap_values_full, X_train_scaled, feature_names=X_train_scaled.columns)
    plt.show()

    # Identify the transformed feature names for latitude and longitude
    latitude_transformed_names = [col for col in X_train_scaled.columns if 'latitude' in col]
    longitude_transformed_names = [col for col in X_train_scaled.columns if 'longitude' in col]
    features_to_exclude_transformed = latitude_transformed_names + longitude_transformed_names

    # Identify the transformed feature names to analyze (those not excluded)
    features_to_analyze_transformed = [
        col for col in X_train_scaled.columns if col not in features_to_exclude_transformed
    ]

    # Get the indexes of the features to analyze
    indices_to_keep = [X_train_scaled.columns.get_loc(col) for col in features_to_analyze_transformed]

    shap_values_subset = shap_values_full[:, indices_to_keep]
    X_train_scaled_subset = X_train_scaled.iloc[:, indices_to_keep]

    # Generates SHAP summary plot excluding latitude and longitude
    print("\n--- SHAP Summary Plot (excluding latitude and longitude) ---")
    shap.summary_plot(shap_values_subset, X_train_scaled_subset, feature_names=features_to_analyze_transformed)
    plt.show()

if __name__ == '__main__':
    trained_model, final_predictions_df = train_predict_xgb_general_density()
    print("\n--- Final Predictions DataFrame (Test Set with Predictions) ---")
    print(final_predictions_df.head())

    perform_shap_analysis(trained_model, X_train_scaled, X_train.columns.tolist())
    print("\n--- SHAP Analysis Complete ---")