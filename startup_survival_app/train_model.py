#!/usr/bin/env python3
"""
Script to train and save the startup survival model
"""

from model import IndiaStartupSurvivalModel, create_benchmark_dataset
import joblib

def main():
    print("Creating benchmark dataset...")
    df = create_benchmark_dataset()
    
    print("Preparing features and target...")
    X = df.drop('survives', axis=1)
    y = df['survives']
    
    print("Training model...")
    model = IndiaStartupSurvivalModel()
    model.fit(X, y)
    
    print("Saving model...")
    joblib.dump(model, 'startup_survival_model.pkl')
    
    print("Model trained and saved successfully!")
    print(f"Dataset shape: {df.shape}")
    print(f"Survival rate: {y.mean():.2%}")

if __name__ == "__main__":
    main()
