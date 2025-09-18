import pandas as pd
import numpy as np
import sys
import os
import time
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

# Get the current directory of get preprocessed csv
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(project_root)

from utils.data_utils import crash_to_df
from kde_model import get_density_scores

# Get the Austing Crash Report csv file
crash_report_df = crash_to_df('Austin_Crash_Report.csv')

# Get the density scores by calling the function
density_scores = get_density_scores()

# if the length of the crash_report_df == density_scores are equal, we add the density scores as a new column
if crash_report_df is not None and len(crash_report_df) == len(density_scores):
    crash_report_df['density_score'] = density_scores
else:
    print("Warning: Length of crash_report_df and density_scores do not match. Cannot directly add as a column.")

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
    'Estimated Total Comprehensive Cost',
]
crash_report_df.drop(columns=columns_to_remove, inplace=True, errors='ignore')



# --- Separating Features and Target ---
X = crash_report_df.drop('density_score', axis=1)
y = crash_report_df['density_score']

# --- Identifying Categorical and Numerical Features ---
categorical_features = ['time_of_day']  # The column that needs One-Hot Encoding
numerical_features = [col for col in X.columns if col not in categorical_features]

# --- Creating a Preprocessing Pipeline ---
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)])

# --- Splitting Data into Training and Testing Sets ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Preprocessing the Data ---
start_time_preprocess = time.time()
X_train_scaled = preprocessor.fit_transform(X_train)
X_test_scaled = preprocessor.transform(X_test)
end_time_preprocess = time.time()
runtime_preprocess = end_time_preprocess - start_time_preprocess

# Convert the scaled arrays back to DataFrames (optional)
X_train_scaled = pd.DataFrame(X_train_scaled, columns=preprocessor.get_feature_names_out())
X_test_scaled = pd.DataFrame(X_test_scaled, columns=preprocessor.get_feature_names_out())

# --- Building and Training the Linear Regression Model ---
start_time_train = time.time()
linear_regression_model = LinearRegression()
linear_regression_model.fit(X_train_scaled, y_train)
end_time_train = time.time()
runtime_train = end_time_train - start_time_train

# --- Making Predictions ---
start_time_predict = time.time()
y_pred_linear = linear_regression_model.predict(X_test_scaled)
end_time_predict = time.time()
runtime_predict = end_time_predict - start_time_predict

# --- Evaluating the Linear Regression Model and Printing Runtime Stats ---
mse_linear = mean_squared_error(y_test, y_pred_linear)
rmse_linear = np.sqrt(mse_linear)
r2_linear = r2_score(y_test, y_pred_linear)

print("\n--- Linear Regression Model ---")
print(f"Preprocessing Runtime: {runtime_preprocess:.4f} seconds")
print(f"Training Runtime: {runtime_train:.4f} seconds")
print(f"Prediction Runtime: {runtime_predict:.4f} seconds")
print(f"Mean Squared Error: {mse_linear:.4f}")
print(f"Root Mean Squared Error: {rmse_linear:.4f}")
print(f"R-squared: {r2_linear:.4f}")