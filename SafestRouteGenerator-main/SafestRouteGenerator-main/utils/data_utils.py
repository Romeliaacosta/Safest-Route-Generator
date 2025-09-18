import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
import os
import datetime

# Function to extract data to a pandas DF

def crash_to_df(filename:str) -> pd.DataFrame:
    '''
        Extracts a csv file from the 'data' folder and returns a pandas data frame object
        containing the data.

        Parameters
        ----------
        filename : str
            Name of the file with the crash data located in the 'data' folder
    '''
    # read from location folder, store into pandas object
    # and remove the missing values in the column road_constr_zone_fl so we can covert the whole column to bool
    # data type
    path = os.path.abspath(f'data/{filename}')
    df = pd.read_csv(path, encoding='latin-1').dropna(subset=['road_constr_zone_fl'])

    # dropping column Reported street prefix because it does not contain any values
    # also dropping columns that are not relevant on initial view to our purposes
    df.drop(columns=['ID','Reported street prefix', 'Crash ID', 'case_id', 'Primary address', 'Secondary address',
                    'point', 'onsys_fl', 'private_dr_fl', 'Is deleted', 'Is temporary record', 'Crash timestamp'], 
                    inplace=True)

    # also dropping the rows missing the longitude and latitude cells since those are essential for our needs
    df.dropna(subset=['longitude', 'latitude', 'rpt_street_sfx', 'rpt_street_name'], inplace=True)

    # in boolean columns, replace True with 1, and false with 0
    df['crash_fatal_fl'] = df['crash_fatal_fl'].astype(int)
    df['road_constr_zone_fl'] = df['road_constr_zone_fl'].astype(int)

    # based on exploratory analysis, we conver the data type of the column 
    # rpt_block_num to 
    df['rpt_block_num'] = pd.to_numeric(df['rpt_block_num'], errors='coerce')
    df.dropna(subset='rpt_block_num', inplace=True)

    # we change the data type of the Crash timestamp (US/Central) column to datetime
    df['Crash timestamp (US/Central)'] = pd.to_datetime(df['Crash timestamp (US/Central)'])

    # TODO 
    #   1) once we do this, we can separate in different columns the day, month, and year
    #   as well as the hour and min. 
    #   2) To this, we can add a column to our data 'is_weekend' to indicate whether a specific 
    #   event happened in the weekend or not
    #   3) Also add another column 'time_of_day' that indicated given the hour whether it was morning,
    #   afternoon or night time.
    #   4) Finally, a final column 'time_since_midnight' to indicate (in seconds) the time that 
    #   has passed since midnight (00:00) of the same day

    # 1)
    df['day'] = df['Crash timestamp (US/Central)'].dt.day
    df['month'] = df['Crash timestamp (US/Central)'].dt.month
    df['year'] = df['Crash timestamp (US/Central)'].dt.year
    df['hour'] = df['Crash timestamp (US/Central)'].dt.hour
    df['minute'] = df['Crash timestamp (US/Central)'].dt.minute
    #2)
    def is_weekend(dt:pd.Timestamp):
        if dt.weekday() >= 5:  # 5 = Saturday, 6 = Sunday
            return 1
        else:
            return 0
    df['is_weekend'] = df['Crash timestamp (US/Central)'].apply(is_weekend)

    #3)
    def period_of_time(dt:pd.Timestamp):
        if dt.hour <= 7 or dt.hour >= 20:
            return 'night'
        elif dt.hour > 7 and dt.hour < 12:
            return 'morning'
        else:
            return 'afternoon'
    df['time_of_day'] = df['Crash timestamp (US/Central)'].apply(period_of_time)
    
    #4)
    def time_diff(dt:datetime):
        midnight = datetime.datetime.combine(dt.date(), datetime.time.min)
        return (dt - midnight).total_seconds()
    df['time_since_midnight'] = df['Crash timestamp (US/Central)'].apply(time_diff)

    # Convert 'units_involved' into numeric values
    df['units_involved_count'] = df['units_involved'].apply(lambda text: text.count('&') + 1 if isinstance(text, str) else 1)
    df['units_involved_count'] = pd.to_numeric(df['units_involved_count'], errors='coerce').fillna(1).astype(int)

    # Replace 'crash_speed_limit' -1 to NaN
    df['crash_speed_limit'] = df['crash_speed_limit'].replace(-1, 0)

    # create a death flag
    df['death_fl'] = np.where(df['death_cnt'] > 0, 1, 0)

    #drop crashcolumns that we don't need it anymore
    df.drop(columns=['Crash timestamp (US/Central)', 'units_involved'], inplace=True)

    return df

def preprocessing(data:pd.DataFrame) -> np.ndarray:
    '''
        Pre processes data for modeling. 
        Receives data dataframes and returns numpy ndarrays of cleaned up dataframe 
        with feature engineering already performed.

        Arguments:
            data : pd.DataFrame

        Returns:
            processed_data : np.ndarray
    '''

    # make a copy of the data frame
    data_copy = data.copy()

    # we will use one hot encoding to encode the categorical data with multiple labels
    one_hot_encod = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    # we will only one hot encode the columns that are categorical
    # so we get the list of categorical columns from our data
    obj_columns = data_copy.select_dtypes('object').columns.to_list()
    # fit and transform categorical data with our one hot encoder
    cat_data_transformed = one_hot_encod.fit_transform(data_copy[obj_columns])
    print('One hot DONE')

    # now the data from before, we need to concatenate it with our numerical data
    # for now, we will only extract the numerical column names
    num_data_columns = data_copy.select_dtypes(['int','float']).columns.to_list()

    # we concatenate both the processed categorical data as well as the numerical data
    data_join = np.concatenate((cat_data_transformed, data_copy[num_data_columns].to_numpy()), axis=1)
    print('Concatenation DONE')
    # finally we can feature scale with Min-Max scaler to normalize all of our data
    # this last part may not be necessary
    scaler = MinMaxScaler()
    processed_data = scaler.fit_transform(data_join)
    print('MinMax Scaler DONE')

    return processed_data

# I created this function below to be able to only get the data points of the coordinates
# out of our file, as numpy arrays
def get_coordinates(data_frame:pd.DataFrame) -> tuple[np.ndarray,np.ndarray]:
    '''
        Function that returns from the given data frame the lat and long coordinates that it
        contains as np 1D arrays. The order is latitude - longitude for the return.
    '''
    lat_data = data_frame['latitude'].to_numpy(dtype='float',copy=True)
    lon_data = data_frame['longitude'].to_numpy(dtype='float',copy=True)

    return lat_data,lon_data