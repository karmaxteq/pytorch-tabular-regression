import pandas as pd 
import numpy as np 

def analyze_dataset (file_path ,dataset_name ):
    print (f"\nDataset: {dataset_name }")
    print ("="*50 )

    # Load the Excel worksheet into a DataFrame.
    df =pd .read_excel (file_path )

    # Report basic shape and a small preview of the data.
    print (f"Shape: {df .shape }")
    print ("\nHead:")
    print (df .head ())

    print ("\nColumns:")
    print (df .columns .tolist ())

    print ("\nDtypes:")
    print (df .dtypes )

    print ("\nMissing values:")
    print (df .isnull ().sum ())

    print ("\nSummary statistics:")
    print (df .describe ())

# Analyze the training dataset for sanity checks.
analyze_dataset ("2.1 training data.xlsx","Training data")

# Analyze the evaluation dataset to confirm schema alignment.
analyze_dataset ("2.2 evaluating data for students.xlsx","Evaluation data")
