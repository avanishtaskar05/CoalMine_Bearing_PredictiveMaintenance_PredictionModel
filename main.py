from src.logger import logger
from src.data_ingestion import data_ingestion
from src.data_preprocessing import data_preprocessing
from src.model_build import model_build
from src.model_evaluate import model_evaluate

def main():
    # Step1: Data Ingestion
    df = data_ingestion()

    # Step2: Data Preprocessing
    X_train_resample, X_test_transform, y_train_resample, y_test = data_preprocessing(df)

    # Step3: Model Building
    automl = model_build(X_train_resample, y_train_resample)

    # Step4: Model Prediction
    y_pred = automl.predict(X_test_transform)  # Unseen Data

    # Step5: Model Evaluation
    report = model_evaluate(y_test, y_pred)
    print(report)
main()