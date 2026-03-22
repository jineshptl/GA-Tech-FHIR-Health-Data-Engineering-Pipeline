import torch
import pandas as pd
import numpy as np
from .models import ModelManager
from .etl import Patients, Observations, Label  # Assuming these are defined elsewhere


# Student exercise functions
def student_exercise_1_convert_to_tensor(df: pd.DataFrame) -> torch.Tensor:
    """
    Student Exercise 1: Convert DataFrame to Tensor

    Convert the processed FHIR DataFrame to a PyTorch tensor.
    The tensor should contain only the feature columns needed for the neural network.

    Args:
        df: DataFrame with processed FHIR features

    Returns:
        torch.Tensor: Tensor with shape (n_samples, n_features)
    """
    feature_columns = ['age', 'married_Divorced', 'married_Married', 'married_Widowed',
                       'married_Never Married', 'glucose', 'triglycerides']

    features_df = df[feature_columns]

    features_np = features_df.values

    tensor = torch.from_numpy(features_np).float()

    return tensor


def student_exercise_2_run_inference(tensor: torch.Tensor, model_manager: ModelManager) -> dict:
    """
    Student Exercise 2: Run Neural Network Inference

    Use the provided model manager to run inference on the input tensor.

    Args:
        tensor: Input features tensor
        model_manager: Pre-trained model manager

    Returns:
        dict: Prediction results with probabilities and classes
        { 'probabilities': np.ndarray,
          'predictions': np.ndarray
        }
    """
    probabilities_tensor = model_manager.predict_proba(tensor)

    predictions_tensor = model_manager.predict_classes(tensor)

    if isinstance(probabilities_tensor, np.ndarray):
        probabilities_np = probabilities_tensor
    else:
        probabilities_np = probabilities_tensor.numpy()

    if isinstance(predictions_tensor, np.ndarray):
        predictions_np = predictions_tensor
    else:
        predictions_np = predictions_tensor.numpy()

    probabilities_np = np.squeeze(probabilities_np)
    predictions_np = np.squeeze(predictions_np)

    return {
        'probabilities': probabilities_np,
        'predictions': predictions_np
    }


class FHIRInferenceEngine:
    """
    Inference engine for stroke prediction using FHIR data.
    Students will work with this class to convert FHIR data to tensors and run inference.
    """

    def __init__(self, model_path: str = "models/stroke_prediction_model.pth"):
        self.model_manager = ModelManager()
        self.model_manager.load_model()
        self.feature_columns = ['age', 'married_Divorced', 'married_Married', 'married_Widowed',
                                'married_Never Married', 'glucose', 'triglycerides']

    def process_fhir_data(self, patient_path: str, observations_path: str) -> pd.DataFrame:
        """
        Process FHIR data through the ETL pipeline to create features.

        Args:
            patient_path: Path to patient FHIR data
            observations_path: Path to observations FHIR data

        Returns:
            pd.DataFrame: Processed features ready for inference
        """
        patients = Patients(patient_path)
        patient_features = patients.pipeline()

        observations = Observations(observations_path, patient_path)
        observation_features = observations.pipeline()

        final_df = patient_features.merge(observation_features, on='id', how='inner')

        return final_df

    def convert_to_tensor(self, df: pd.DataFrame) -> torch.Tensor:
        """
        Convert processed DataFrame to PyTorch tensor for neural network inference.

        Args:
            df: DataFrame with processed features

        Returns:
            torch.Tensor: Tensor ready for neural network input
        """
        missing_features = set(self.feature_columns) - set(df.columns)
        if missing_features:
            # Note: This check relies on the ETL steps being fully correct
            raise ValueError(f"Missing required features: {missing_features}")

        return student_exercise_1_convert_to_tensor(df)

    def predict_stroke_risk(self, tensor: torch.Tensor) -> dict:
        """
        Predict stroke risk using the neural network model.

        Args:
            tensor: Input features tensor

        Returns:
            dict: Prediction results with probabilities and classes
        """

        return student_exercise_2_run_inference(tensor, self.model_manager)

    def run_inference_pipeline(self, patient_path: str, observations_path: str) -> dict:
        """
        Complete inference pipeline: process FHIR data, convert to tensor, and predict.

        Args:
            patient_path: Path to patient FHIR data
            observations_path: Path to observations FHIR data

        Returns:
            dict: Complete inference results
        """
        print("Processing FHIR data...")
        processed_df = self.process_fhir_data(patient_path, observations_path)

        print("Converting to tensor...")
        tensor = self.convert_to_tensor(processed_df)

        print("Running neural network inference...")
        predictions = self.predict_stroke_risk(tensor)

        # Add patient IDs to results
        results = {
            'patient_ids': processed_df['id'].tolist(),
            'features': processed_df[self.feature_columns].to_dict('records'),
            'predictions': predictions
        }

        return results


def complete_pipeline(patient_path: str, observations_path: str) -> dict:
    """
    Complete Inference Pipeline

    Args:
        patient_path: Path to patient FHIR data
        observations_path: Path to observations FHIR data

    Returns:
        dict: Complete inference results
    """
    # NOTE: This function relies on external solution classes (PatientsSolution, etc.)
    # and is provided for testing the entire pipeline.
    # 1. Process FHIR data using ETL classes
    # Assuming PatientsSolution, ObservationsSolution, etc. are correct implementations
    # for testing purposes
    # patients = PatientsSolution(patient_path)
    # patient_features = patients.pipeline()

    # observations = ObservationsSolution(observations_path, patient_path)
    # observation_features = observations.pipeline()

    # # Merge features
    # final_df = patient_features.merge(observation_features, on='id', how='inner')

    # # 2. Convert to tensor
    # tensor = neural_network_exercise_1_solution(final_df)

    # # 3. Run inference
    # model_manager = ModelManager()
    # model_manager.load_model()
    # predictions = neural_network_exercise_2_solution(tensor, model_manager)

    # # 4. Return results
    # return {
    #     'patient_ids': final_df['id'].tolist(),
    #     'features': final_df[['age', 'married_Divorced', 'married_Married', 'married_Widowed',
    #                          'married_Never Married', 'glucose', 'triglycerides']].to_dict('records'),
    #     'predictions': predictions
    # }

    # Running the full engine for robust testing
    engine = FHIRInferenceEngine()
    return engine.run_inference_pipeline(patient_path, observations_path)
