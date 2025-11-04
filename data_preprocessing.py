"""
Data Preprocessing Pipeline for Fitness Center Revenue Prediction
===================================================================

This module handles all data cleaning, transformation, and feature engineering.

Author: ML Pipeline Team
Date: 2025-11-01
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class FitnessDataPreprocessor:
    """
    Handles all data preprocessing for fitness center revenue prediction.
    
    Main tasks:
    1. Data cleaning
    2. Handling missing values
    3. Outlier detection and treatment
    4. Feature engineering
    5. Data transformation
    """
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        
    def load_data(self, filepath):
        """
        Load data from CSV file.
        
        Expected columns:
        - date: Date in YYYY-MM-DD format
        - revenue: Total monthly revenue
        - member_count: Number of active members
        - staff_count: Number of staff members
        - marketing_spend: Monthly marketing budget
        - class_count: Number of classes offered
        - new_members: New member signups
        - churned_members: Members who left
        
        Args:
            filepath (str): Path to CSV file
            
        Returns:
            pd.DataFrame: Loaded data
        """
        print("Loading data...")
        df = pd.read_csv(filepath)
        
        # Convert date column to datetime
        df['date'] = pd.to_datetime(df['date'])
        
        # Sort by date
        df = df.sort_values('date').reset_index(drop=True)
        
        print(f"Loaded {len(df)} records from {df['date'].min()} to {df['date'].max()}")
        return df
    
    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset.
        
        Strategy:
        - Numeric columns: Fill with median
        - Time-dependent: Forward fill (use previous value)
        - Critical columns: Interpolate
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with missing values handled
        """
        print("\nHandling missing values...")
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"Found missing values:\n{missing_counts[missing_counts > 0]}")
        
        # Numeric columns - fill with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].isnull().sum() > 0:
                median_value = df[col].median()
                df[col].fillna(median_value, inplace=True)
                print(f"  Filled {col} with median: {median_value}")
        
        # Time series - forward fill for continuity
        df.fillna(method='ffill', inplace=True)
        
        # Any remaining - backward fill
        df.fillna(method='bfill', inplace=True)
        
        print("Missing values handled!")
        return df
    
    def remove_outliers(self, df, columns, n_std=3):
        """
        Remove or cap outliers using standard deviation method.
        
        Outlier definition: Values beyond mean ± n_std * standard_deviation
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to check for outliers
            n_std (int): Number of standard deviations (default: 3)
            
        Returns:
            pd.DataFrame: Dataframe with outliers handled
        """
        print(f"\nDetecting outliers ({n_std} std threshold)...")
        
        df_clean = df.copy()
        
        for col in columns:
            if col not in df.columns:
                continue
                
            mean = df[col].mean()
            std = df[col].std()
            lower_bound = mean - n_std * std
            upper_bound = mean + n_std * std
            
            # Count outliers
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            
            if len(outliers) > 0:
                print(f"  {col}: Found {len(outliers)} outliers")
                print(f"    Range: {lower_bound:.2f} to {upper_bound:.2f}")
                
                # Cap outliers instead of removing
                df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
        
        return df_clean
    
    def create_lag_features(self, df, columns, lags=[1, 2, 3]):
        """
        Create lagged features (previous period values).
        
        Example: If lags=[1,2,3], creates:
        - revenue_lag_1: Revenue from 1 month ago
        - revenue_lag_2: Revenue from 2 months ago
        - revenue_lag_3: Revenue from 3 months ago
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to create lags for
            lags (list): List of lag periods
            
        Returns:
            pd.DataFrame: Dataframe with lag features
        """
        print("\nCreating lag features...")
        
        df_lagged = df.copy()
        
        for col in columns:
            if col not in df.columns:
                continue
                
            for lag in lags:
                new_col = f"{col}_lag_{lag}"
                df_lagged[new_col] = df_lagged[col].shift(lag)
                print(f"  Created {new_col}")
        
        return df_lagged
    
    def create_rolling_features(self, df, columns, windows=[3, 6, 12]):
        """
        Create rolling window statistics.
        
        Calculates mean and std over specified windows.
        
        Example: window=3 creates:
        - revenue_rolling_mean_3: Average of last 3 months
        - revenue_rolling_std_3: Std deviation of last 3 months
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to create rolling features for
            windows (list): Window sizes in months
            
        Returns:
            pd.DataFrame: Dataframe with rolling features
        """
        print("\nCreating rolling features...")
        
        df_rolling = df.copy()
        
        for col in columns:
            if col not in df.columns:
                continue
                
            for window in windows:
                # Rolling mean
                mean_col = f"{col}_rolling_mean_{window}"
                df_rolling[mean_col] = df_rolling[col].rolling(window=window).mean()
                print(f"  Created {mean_col}")
                
                # Rolling standard deviation (volatility)
                std_col = f"{col}_rolling_std_{window}"
                df_rolling[std_col] = df_rolling[col].rolling(window=window).std()
                print(f"  Created {std_col}")
        
        return df_rolling
    
    def create_rate_of_change_features(self, df, columns):
        """
        Create rate of change features (growth rates).
        
        Calculates: (current - previous) / previous
        
        Example:
        - revenue_rate_of_change: Month-over-month revenue growth
        - member_count_rate_of_change: Member growth rate
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to calculate rate of change
            
        Returns:
            pd.DataFrame: Dataframe with rate of change features
        """
        print("\nCreating rate of change features...")
        
        df_roc = df.copy()
        
        for col in columns:
            if col not in df.columns:
                continue
                
            new_col = f"{col}_rate_of_change"
            df_roc[new_col] = df_roc[col].pct_change()
            print(f"  Created {new_col}")
        
        return df_roc
    
    def create_date_features(self, df, date_column='date'):
        """
        Extract useful features from date column.
        
        Creates:
        - month: Month of year (1-12)
        - quarter: Quarter (1-4)
        - year: Year
        - day_of_week: Day of week (0-6)
        - is_year_start: Boolean for January
        - is_quarter_start: Boolean for first month of quarter
        - month_sin, month_cos: Cyclical encoding of month
        
        Args:
            df (pd.DataFrame): Input dataframe
            date_column (str): Name of date column
            
        Returns:
            pd.DataFrame: Dataframe with date features
        """
        print("\nCreating date features...")
        
        df_date = df.copy()
        
        # Extract basic date components
        df_date['month'] = df_date[date_column].dt.month
        df_date['quarter'] = df_date[date_column].dt.quarter
        df_date['year'] = df_date[date_column].dt.year
        df_date['day_of_week'] = df_date[date_column].dt.dayofweek
        
        # Special indicators
        df_date['is_year_start'] = (df_date['month'] == 1).astype(int)
        df_date['is_quarter_start'] = df_date['month'].isin([1, 4, 7, 10]).astype(int)
        
        # Cyclical encoding for month (important for ML models)
        df_date['month_sin'] = np.sin(2 * np.pi * df_date['month'] / 12)
        df_date['month_cos'] = np.cos(2 * np.pi * df_date['month'] / 12)
        
        print("  Created: month, quarter, year, day_of_week")
        print("  Created: is_year_start, is_quarter_start")
        print("  Created: month_sin, month_cos")
        
        return df_date
    
    def create_interaction_features(self, df):
        """
        Create interaction features between variables.
        
        Examples:
        - revenue_per_member: Total revenue / member count
        - marketing_per_staff: Marketing spend / staff count
        - members_per_staff: Member count / staff count
        - marketing_efficiency: New members / marketing spend
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with interaction features
        """
        print("\nCreating interaction features...")
        
        df_interact = df.copy()
        
        # Revenue efficiency
        if 'revenue' in df.columns and 'member_count' in df.columns:
            df_interact['revenue_per_member'] = df_interact['revenue'] / df_interact['member_count']
            print("  Created revenue_per_member")
        
        # Marketing efficiency
        if 'new_members' in df.columns and 'marketing_spend' in df.columns:
            df_interact['marketing_efficiency'] = df_interact['new_members'] / (df_interact['marketing_spend'] + 1)
            print("  Created marketing_efficiency")
        
        # Staffing ratios
        if 'member_count' in df.columns and 'staff_count' in df.columns:
            df_interact['members_per_staff'] = df_interact['member_count'] / (df_interact['staff_count'] + 1)
            print("  Created members_per_staff")
        
        # Class utilization
        if 'member_count' in df.columns and 'class_count' in df.columns:
            df_interact['members_per_class'] = df_interact['member_count'] / (df_interact['class_count'] + 1)
            print("  Created members_per_class")
        
        # Churn rate
        if 'churned_members' in df.columns and 'member_count' in df.columns:
            df_interact['churn_rate'] = df_interact['churned_members'] / df_interact['member_count']
            print("  Created churn_rate")
        
        return df_interact
    
    def prepare_features(self, df, target_column='revenue'):
        """
        Complete feature preparation pipeline.
        
        Applies all transformations in correct order:
        1. Handle missing values
        2. Remove outliers
        3. Create date features
        4. Create lag features
        5. Create rolling features
        6. Create rate of change features
        7. Create interaction features
        
        Args:
            df (pd.DataFrame): Raw input dataframe
            target_column (str): Name of target variable
            
        Returns:
            tuple: (X, y, feature_names)
                - X: Feature matrix
                - y: Target vector
                - feature_names: List of feature names
        """
        print("\n" + "="*60)
        print("STARTING COMPLETE FEATURE PREPARATION PIPELINE")
        print("="*60)
        
        # Step 1: Handle missing values
        df = self.handle_missing_values(df)
        
        # Step 2: Remove outliers
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_column in numeric_cols:
            numeric_cols.remove(target_column)
        df = self.remove_outliers(df, numeric_cols)
        
        # Step 3: Create date features
        df = self.create_date_features(df)
        
        # Step 4: Create lag features
        lag_columns = ['revenue', 'member_count', 'marketing_spend']
        df = self.create_lag_features(df, lag_columns, lags=[1, 2, 3])
        
        # Step 5: Create rolling features
        rolling_columns = ['revenue', 'member_count']
        df = self.create_rolling_features(df, rolling_columns, windows=[3, 6])
        
        # Step 6: Create rate of change features
        roc_columns = ['revenue', 'member_count', 'staff_count']
        df = self.create_rate_of_change_features(df, roc_columns)
        
        # Step 7: Create interaction features
        df = self.create_interaction_features(df)
        
        # Remove rows with NaN values created by lag/rolling features
        df = df.dropna()
        
        print("\n" + "="*60)
        print(f"FEATURE PREPARATION COMPLETE!")
        print(f"Final dataset: {len(df)} rows, {len(df.columns)} columns")
        print("="*60)
        
        # Separate features and target
        # Exclude date and target from features
        exclude_cols = ['date', target_column]
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        X = df[feature_cols]
        y = df[target_column]
        
        self.feature_names = feature_cols
        
        return X, y, feature_cols


def create_sample_data():
    """
    Create sample fitness center data for demonstration.
    
    Returns:
        pd.DataFrame: Sample dataset
    """
    print("\nCreating sample data...")
    
    # Generate 36 months of data
    dates = pd.date_range(start='2022-01-01', periods=36, freq='MS')
    
    np.random.seed(42)
    
    # Base values
    base_members = 100
    base_staff = 5
    base_classes = 10
    base_marketing = 1000
    
    data = []
    
    for i, date in enumerate(dates):
        month = date.month
        
        # Simulate growth trend
        growth_factor = 1 + (i * 0.02)
        
        # Seasonal patterns (New Year boost, summer decline)
        seasonal_factor = 1.0
        if month == 1:
            seasonal_factor = 1.3  # New Year resolution rush
        elif month == 2:
            seasonal_factor = 1.15
        elif month in [6, 7, 8]:
            seasonal_factor = 0.85  # Summer decline
        elif month == 9:
            seasonal_factor = 1.1  # Back to routine
        
        # Calculate values with some randomness
        members = int(base_members * growth_factor * seasonal_factor + np.random.normal(0, 10))
        staff = base_staff + int(i / 6)  # Add staff gradually
        classes = base_classes + int(i / 4)  # Add classes gradually
        marketing = base_marketing + (i * 50) + np.random.uniform(-200, 200)
        
        new_members = int(members * 0.08 * seasonal_factor + np.random.normal(0, 3))
        churned_members = int(members * 0.05 + np.random.normal(0, 2))
        
        # Calculate revenue
        membership_revenue = members * 95  # $95 per member
        class_revenue = classes * 20 * 15  # $20 per class * 15 attendees
        pt_revenue = staff * 1500  # Personal training
        retail_revenue = members * 3  # Small retail
        
        total_revenue = (membership_revenue + class_revenue + 
                        pt_revenue + retail_revenue) * seasonal_factor
        total_revenue += np.random.normal(0, 2000)  # Add some noise
        
        data.append({
            'date': date,
            'revenue': round(total_revenue, 2),
            'member_count': members,
            'staff_count': staff,
            'marketing_spend': round(marketing, 2),
            'class_count': classes,
            'new_members': new_members,
            'churned_members': churned_members
        })
    
    df = pd.DataFrame(data)
    print(f"Created {len(df)} months of sample data")
    print(f"\nData summary:")
    print(df.describe())
    
    return df


if __name__ == "__main__":
    """
    Example usage of the data preprocessing pipeline.
    """
    
    print("\n" + "="*60)
    print("FITNESS CENTER DATA PREPROCESSING PIPELINE")
    print("="*60)
    
    # Create sample data
    df = create_sample_data()
    
    # Save sample data
    df.to_csv('sample_fitness_data.csv', index=False)
    print("\nSample data saved to 'sample_fitness_data.csv'")
    
    # Initialize preprocessor
    preprocessor = FitnessDataPreprocessor()
    
    # Prepare features
    X, y, feature_names = preprocessor.prepare_features(df, target_column='revenue')
    
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    print(f"\nNumber of features: {len(feature_names)}")
    print("\nFeature names:")
    for i, name in enumerate(feature_names, 1):
        print(f"  {i}. {name}")
    
    # Display sample of prepared data
    print("\n" + "="*60)
    print("SAMPLE OF PREPARED DATA (first 5 rows)")
    print("="*60)
    print(X.head())
    
    print("\n" + "="*60)
    print("TARGET VALUES (first 5 rows)")
    print("="*60)
    print(y.head())
    
    print("\n✅ Data preprocessing pipeline completed successfully!")