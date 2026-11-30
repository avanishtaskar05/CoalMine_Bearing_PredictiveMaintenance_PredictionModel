from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from imblearn.over_sampling import SMOTE
from src.logger import logger

def data_preprocessing(df):
    try:
        # Step1: Drop the duplicates
        logger.info(f'Data Preprocessing Started')
        df.drop_duplicates(inplace = True)
        logger.info(f'After dropping duplicated values: {df.shape}')
        # Step2: Feature Engineering: Create new features based on existing columns

        # Step3: Split the dataset into X and y
        X = df.drop(columns = ['timestamp', 'mine_id', 
                               'conveyor_id', 'idler_id',
                               'record_id','failure_within_7_days'])
        y = df['failure_within_7_days']

        logger.info(f'Independent Column (X): {X.columns}')
        logger.info(f'Target Column (y): {y.name}')

        # Step4: Split the dataset into Seen and Unseen
        X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                            test_size = 0.3,
                                                            random_state = 1)
        logger.info(f'Train data shape: {X_train.shape} | Test data shape: {X_test.shape}')

        # Step5: Split the dataset into numerical and categorical columns
        numerical_cols = X_train.select_dtypes(exclude = ['object']).columns
        categorical_cols = X_train.select_dtypes(include = ['object']).columns

        # Step6: Build numerical pipeline
        numerical_pipeline = Pipeline([
            ('imputer', KNNImputer()),
            ('scaler', MinMaxScaler())
        ])

        # Step7: Build categorical pipeline
        categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy = 'most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown = 'ignore'))
        ])

        # Step8: Use Column transformer to concat the numerical and categorical pipelines
        transformer = ColumnTransformer([('numerical_pipeline', numerical_pipeline, numerical_cols),
                                         ('categorical_pipeline', categorical_pipeline, categorical_cols)])

        # Step9: Use transformer on train and test data
        X_train_transform = transformer.fit_transform(X_train) # Seen data
        X_test_transform = transformer.fit_transform(X_test)   # Unseen data

        logger.info(f'Train transformed data shape: {X_train_transform.shape} | Test transformed data shape: {X_test_transform.shape}')

        # Step10: Use SMOTE to balance the target column
        sm = SMOTE(random_state = 1)
        X_train_resample, y_train_resample = sm.fit_resample(X_train, y_train)

        logger.info(f'Before Resample y_train: {y_train.shape} | After Resample y_train: {y_train_resample}')

        # Return the preprocessed data
        logger.info(f'The Data Preprocessing Completed Successfully')
        return X_train_resample, X_test_transform, y_train_resample, y_test
  
    except Exception as e:
        logger.exception(f'Error Occured {e}')
    raise