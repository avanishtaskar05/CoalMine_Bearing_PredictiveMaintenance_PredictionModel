from flaml import AutoML
from pathlib import Path
from src.logger import logger

# Define path_lib
path_lib = Path(__file__).parent.parent

# Define path 
path_root= path_lib/"logs"

def model_build(X_train_resample, y_train_resample):
    try:
        logger.info(f"Starting model building")
        automl = AutoML()
        automl_settings = {
            "time_budget" : 60,                     # in seconds
            "metric" : 'accuracy',                  # Primary metrics for hyperplane
            "task" : "classification",              # Task type
            "log_file_name" : path_root/'flaml.log' # flaml log file 
        }
        automl.fit(X_train_resample, y_train_resample, 
                   **automl_settings)           # Seen Data
        logger.info(f"Model building completed successfully.")
        return automl
    except Exception as e:
        logger.error(f"Error occured in model building: {e}")
    raise