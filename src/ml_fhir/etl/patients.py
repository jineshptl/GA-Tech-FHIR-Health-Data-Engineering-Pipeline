import pandas as pd
from datetime import datetime
from ._base import DataFrameFromJSONMixin
import numpy as np  # Used for robust type handling


class Patients(DataFrameFromJSONMixin):
    def __init__(self, path):
        super().__init__(path)

    def get_age(self, dob, input_date='2023-11-05'):
        '''
        Question 1-1
        Calculate the age of the patient.

        Create a function that calculates the age based on the birthday and a given date. This will be used to apply to each row of the
        patient dataframe.

        For example if the dob is 2000-01-01 and the input_date is 2024-01-03 then the age is 24

        inputs:
        dob: string birthdate of patient
        input_date: string date used to calculate the age. yyyy-mm-dd

        Output:
        age_years: integer the age of the patient in years
        '''

        if pd.isna(dob):
            return np.nan

        # Convert dates to datetime objects
        dob_dt = datetime.strptime(dob, '%Y-%m-%d')
        calc_dt = datetime.strptime(input_date, '%Y-%m-%d')

        # Calculate age difference in years
        age = calc_dt.year - dob_dt.year

        # Adjust age if the birthday has not occurred yet this year
        # Check if the current date (month, day) is before the birthday (month, day)
        if (calc_dt.month, calc_dt.day) < (dob_dt.month, dob_dt.day):
            age -= 1

        return age

    def get_marital_status(self, df: pd.DataFrame):
        '''
        Question 1-2
        One hot encode the marital status. Take the existing dataframe and add the marital status columns.
         You can use built in pandas function for this.

        The columns added should be the following. It should be an integer 0 or 1.
        married_Divorced

        married_Married

        married_Never Married

        married_Widowed


        Input: pandas dataframe
        Output: pandas dataframe
        '''

        # 1. Standardize the categorical value: FHIR data often has maritalStatus as a complex object.
        # We need to extract the relevant text/code string for reliable one-hot encoding.
        def extract_status(status):
            # Check for NaN (missing status)
            if pd.isna(status):
                return 'Unknown'
            # If it's a dictionary (common FHIR structure), try to extract 'text'
            if isinstance(status, dict) and 'text' in status:
                return status['text']
            # Fallback to the value itself (if already flattened as a string)
            return str(status)

        df['status_clean'] = df['maritalStatus'].apply(extract_status).str.title().str.replace(' ', '')

        # 2. Use pd.get_dummies() for one-hot encoding
        # This will create columns like 'married_Married', 'married_Divorced', etc.
        marital_dummies = pd.get_dummies(df['status_clean'], prefix='married', dtype=int)

        # 3. Define the required final columns based on the prompt
        required_cols = [
            "married_Divorced",
            "married_Married",
            "married_Widowed",
            "married_NeverMarried"  # Note: Adjusted to remove space if status_clean removed it.
        ]

        # 4. Concatenate dummies and drop intermediate/source columns
        df = pd.concat([df.drop(['maritalStatus', 'status_clean'], axis=1, errors='ignore'), marital_dummies], axis=1)

        # 5. Ensure all required columns exist (filling with 0 if a status type is missing in the dataset)
        # And rename 'NeverMarried' to 'Never Married' if the prompt insists on the space
        final_cols = []
        for col_name in required_cols:
            # Check if the column was created by get_dummies
            if col_name in df.columns:
                final_cols.append(col_name)
            # Handle the case where the column exists but is named slightly differently (e.g., due to case or spacing)
            elif col_name.replace(' ', '') in df.columns:
                # Rename to the exact required name
                df.rename(columns={col_name.replace(' ', ''): col_name}, inplace=True)
                final_cols.append(col_name)
            else:
                # Fill missing required columns with 0
                df[col_name] = 0
                final_cols.append(col_name)

        # Since the prompt requires 'married_Never Married' (with space), let's ensure that column is present
        # and delete the version without the space if it exists
        if 'married_NeverMarried' in df.columns:
            # Assuming 'NeverMarried' is the output of the status_clean logic above
            df.rename(columns={'married_NeverMarried': 'married_Never Married'}, inplace=True)

        # Now, ensure the four specific columns required by the prompt are exactly as needed:
        final_required_cols = [
            "married_Divorced",
            "married_Married",
            "married_Widowed",
            "married_Never Married"
        ]

        # Re-verify and ensure integer type
        for col in final_required_cols:
            if col not in df.columns:
                df[col] = 0  # Safety fallback
            df[col] = df[col].astype(int)

        return df

    def pipeline(self):
        """
        Complete pipeline for processing patient data.
        This combines both age calculation and marital status encoding.
        """
        patient_df = self.data.copy()

        # Exercise 1-1: Calculate age
        # Note: self.get_age uses the default '2023-11-05' date unless overridden
        patient_df["age"] = patient_df['birthDate'].apply(self.get_age)

        # Exercise 1-2: One-hot encode marital status
        patient_df = self.get_marital_status(patient_df)

        return patient_df[
            ['id', 'age', 'married_Divorced', 'married_Married', 'married_Widowed', 'married_Never Married']]
