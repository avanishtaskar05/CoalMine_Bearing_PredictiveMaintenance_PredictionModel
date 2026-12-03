from flaml import AutoML
from src.logger import logger
from pathlib import Path
import pickle as pkl

# Define path_lib 
path_lib = Path(__file__).parent.parent

# Define path for logs and models
path_logs = path_lib/"logs"
path_models = path_lib/"models"

# If folders do not exists, create them 
path_logs.mkdir(parents = True, exist_ok=True)     # parents = True for access 
path_models.mkdir(parents = True, exist_ok=True)   # exists_ok = To check if folder already exists

def model_build(X_train_resample, y_train_resample):
    try:
        automl = AutoML()
        automl_settings = {
            "time_budget" : 60,                     # in seconds
            "metric" : 'accuracy',                  # Primary metrics for hyperplane
            "task" : "classification",              # Task type
            "log_file_name" : path_logs/'flaml.log' # flaml log file 
        }
        logger.info(f"Model Building Started")

        automl.fit(X_train_resample, 
                   y_train_resample,
                   **automl_settings)
        logger.info(f"Model Building Completed Successfully")

        # Saving pickle file of the model
        model_path = path_models/'automl_model.pkl'
        with open(model_path, "wb") as f:
            pkl.dump(automl, f)

            return automl
    except Exception as e:
        logger.error(f"Error occurred in model building: {e}")
    raise
