'''from sklearn.metrics import classification_report
from src.logger import logger

def model_evaluate(y_test, y_pred):
    try:
        logger.info(f"Starting model evaluation")
        report = classification_report(y_test, y_pred)
        logger.info(f"Model evaluation completed successfully.")
        return report
    except Exception as e:
        logger.info(f"Error occurred in model evaluation: {e}")
    raise
'''