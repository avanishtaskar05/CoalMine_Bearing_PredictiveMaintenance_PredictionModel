'''from flaml import AutoML
from src.logger import logger

def mode_predict(automl, X_test_transform):
    try:
        logger.info(f"Starting model prediction")
        y_pred = automl.predict(X_test_transform)  # Unseen Data
        logger.info(f"Model prediction completed successfully.")
        return y_pred
    
    except Exception as e:
        logger.info(f"Error occured in model prediction: {e}")
    raise
'''