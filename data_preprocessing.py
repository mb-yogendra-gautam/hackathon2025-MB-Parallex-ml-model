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
        - revenue_per_visitor: Daily revenue / daily visitors
        - marketing_efficiency: New members / marketing spend
        - product_mix ratios and more
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with interaction features
        """
        print("\nCreating interaction features...")
        
        df_interact = df.copy()
        
        # Revenue efficiency metrics
        if 'total_revenue' in df.columns and 'member_count' in df.columns:
            df_interact['revenue_per_member'] = df_interact['total_revenue'] / (df_interact['member_count'] + 1)
            print("  Created revenue_per_member")
        
        if 'total_revenue' in df.columns and 'daily_visitors' in df.columns:
            df_interact['revenue_per_visitor'] = df_interact['total_revenue'] / (df_interact['daily_visitors'] + 1)
            print("  Created revenue_per_visitor")
        
        # Marketing efficiency
        if 'new_members' in df.columns and 'marketing_spend' in df.columns:
            df_interact['marketing_efficiency'] = df_interact['new_members'] / (df_interact['marketing_spend'] + 1)
            print("  Created marketing_efficiency")
        
        # Staffing ratios
        if 'member_count' in df.columns and 'staff_count' in df.columns:
            df_interact['members_per_staff'] = df_interact['member_count'] / (df_interact['staff_count'] + 1)
            print("  Created members_per_staff")
        
        if 'daily_visitors' in df.columns and 'staff_count' in df.columns:
            df_interact['visitors_per_staff'] = df_interact['daily_visitors'] / (df_interact['staff_count'] + 1)
            print("  Created visitors_per_staff")
        
        # Class utilization
        if 'member_count' in df.columns and 'class_count' in df.columns:
            df_interact['members_per_class'] = df_interact['member_count'] / (df_interact['class_count'] + 1)
            print("  Created members_per_class")
        
        # Churn rate
        if 'churned_members' in df.columns and 'member_count' in df.columns:
            df_interact['churn_rate'] = df_interact['churned_members'] / (df_interact['member_count'] + 1)
            print("  Created churn_rate")
        
        # Product mix ratios (what % of revenue comes from each source)
        if 'total_revenue' in df.columns:
            if 'membership_revenue' in df.columns:
                df_interact['membership_revenue_ratio'] = df_interact['membership_revenue'] / (df_interact['total_revenue'] + 1)
                print("  Created membership_revenue_ratio")
            
            if 'class_revenue' in df.columns:
                df_interact['class_revenue_ratio'] = df_interact['class_revenue'] / (df_interact['total_revenue'] + 1)
                print("  Created class_revenue_ratio")
            
            if 'pt_revenue' in df.columns:
                df_interact['pt_revenue_ratio'] = df_interact['pt_revenue'] / (df_interact['total_revenue'] + 1)
                print("  Created pt_revenue_ratio")
            
            if 'retail_revenue' in df.columns:
                df_interact['retail_revenue_ratio'] = df_interact['retail_revenue'] / (df_interact['total_revenue'] + 1)
                print("  Created retail_revenue_ratio")
        
        # Trainer productivity
        if 'pt_revenue' in df.columns and 'trainer_count' in df.columns:
            df_interact['pt_revenue_per_trainer'] = df_interact['pt_revenue'] / (df_interact['trainer_count'] + 1)
            print("  Created pt_revenue_per_trainer")
        
        # Visitor conversion rate
        if 'member_count' in df.columns and 'daily_visitors' in df.columns:
            df_interact['member_to_visitor_ratio'] = df_interact['member_count'] / (df_interact['daily_visitors'] + 1)
            print("  Created member_to_visitor_ratio")
        
        return df_interact
    
    def prepare_features(self, df, target_column='total_revenue'):
        """
        Complete feature preparation pipeline for daily data.
        
        Applies all transformations in correct order:
        1. Handle missing values
        2. Remove outliers
        3. Create date features
        4. Create lag features (daily)
        5. Create rolling features (daily windows)
        6. Create rate of change features
        7. Create interaction features
        
        Args:
            df (pd.DataFrame): Raw input dataframe with daily records
            target_column (str): Name of target variable (default: 'total_revenue')
            
        Returns:
            tuple: (X, y, feature_names)
                - X: Feature matrix
                - y: Target vector
                - feature_names: List of feature names
        """
        print("\n" + "="*60)
        print("STARTING COMPLETE FEATURE PREPARATION PIPELINE (DAILY DATA)")
        print("="*60)
        
        # Step 1: Handle missing values
        df = self.handle_missing_values(df)
        
        # Step 2: Remove outliers (but keep the revenue columns intact)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # Remove all revenue columns and target from outlier detection
        revenue_cols = [col for col in numeric_cols if 'revenue' in col.lower()]
        for col in revenue_cols + [target_column]:
            if col in numeric_cols:
                numeric_cols.remove(col)
        df = self.remove_outliers(df, numeric_cols)
        
        # Step 3: Create date features
        df = self.create_date_features(df)
        
        # Step 4: Create lag features for daily data
        # Use 1, 7, 14 days (yesterday, last week, 2 weeks ago)
        lag_columns = ['total_revenue', 'member_count', 'daily_visitors', 
                      'marketing_spend', 'class_revenue', 'pt_revenue']
        df = self.create_lag_features(df, lag_columns, lags=[1, 7, 14])
        
        # Step 5: Create rolling features with daily windows
        # 7-day (weekly), 14-day (bi-weekly), 30-day (monthly)
        rolling_columns = ['total_revenue', 'member_count', 'daily_visitors', 
                          'membership_revenue', 'class_revenue', 'pt_revenue']
        df = self.create_rolling_features(df, rolling_columns, windows=[7, 14, 30])
        
        # Step 6: Create rate of change features
        roc_columns = ['total_revenue', 'member_count', 'daily_visitors', 'staff_count']
        df = self.create_rate_of_change_features(df, roc_columns)
        
        # Step 7: Create interaction features
        df = self.create_interaction_features(df)
        
        # Remove rows with NaN values created by lag/rolling features
        initial_rows = len(df)
        df = df.dropna()
        rows_removed = initial_rows - len(df)
        print(f"\nRemoved {rows_removed} rows with NaN values (from lag/rolling features)")
        
        print("\n" + "="*60)
        print(f"FEATURE PREPARATION COMPLETE!")
        print(f"Final dataset: {len(df)} rows, {len(df.columns)} columns")
        print("="*60)
        
        # Separate features and target
        # Exclude date and target from features
        exclude_cols = ['date', target_column]
        feature_cols = [col for col in df.columns if col not in exclude_cols]

        print(f"feature_cols: {feature_cols}")
        X = df[feature_cols]
        print(f"X: {X.head()}")
        print(f"X: {X.tail()}")

        y = df[target_column]
        print(f"y: {y.head()}")
        print(f"y: {y.tail()}")
        
        self.feature_names = feature_cols
        
        return X, y, feature_cols


def create_sample_data():
    """
    Create sample fitness center data for demonstration with daily granularity.
    Generates data for the last 2 years with breakdowns by product/service type.
    
    Products/Services included:
    - Membership subscriptions (monthly recurring)
    - Drop-in visits (daily)
    - Group fitness classes (per class)
    - Personal training sessions (per session)
    - Retail sales (merchandise, supplements)
    - Spa/wellness services
    - Juice bar sales
    
    Returns:
        pd.DataFrame: Sample dataset with daily records
    """
    print("\nCreating daily sample data for last 2 years...")
    
    # Generate daily data for last 2 years (730 days)
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=730)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    np.random.seed(42)
    
    # Base values for the gym
    base_members = 250  # Active members
    base_staff = 12  # Staff members
    base_trainers = 8  # Personal trainers
    daily_marketing_budget = 150  # Average daily marketing spend
    
    data = []
    
    for i, date in enumerate(dates):
        day_of_week = date.dayofweek  # 0=Monday, 6=Sunday
        month = date.month
        day_of_year = date.dayofyear
        
        # Growth trend over 2 years (gradual increase)
        growth_factor = 1 + (i / len(dates)) * 0.25  # 25% growth over 2 years
        
        # Seasonal patterns
        seasonal_factor = 1.0
        if month == 1:
            seasonal_factor = 1.4  # New Year resolution rush
        elif month == 2:
            seasonal_factor = 1.25
        elif month in [6, 7, 8]:
            seasonal_factor = 0.80  # Summer decline (vacations)
        elif month == 9:
            seasonal_factor = 1.15  # Back to routine
        elif month in [11, 12]:
            seasonal_factor = 0.90  # Holiday season
        
        # Day of week patterns (weekends are quieter)
        weekday_factor = 1.0
        if day_of_week in [0, 1, 2, 3]:  # Mon-Thu
            weekday_factor = 1.2
        elif day_of_week == 4:  # Friday
            weekday_factor = 1.0
        elif day_of_week == 5:  # Saturday
            weekday_factor = 0.9
        elif day_of_week == 6:  # Sunday
            weekday_factor = 0.7
        
        # Calculate member count with variations
        active_members = int(base_members * growth_factor * seasonal_factor + np.random.normal(0, 15))
        active_members = max(50, active_members)  # Minimum 50 members
        
        # Staff adjusts with member count
        staff_count = base_staff + int((active_members - base_members) / 40)
        staff_count = max(8, staff_count)
        
        trainer_count = base_trainers + int((active_members - base_members) / 50)
        trainer_count = max(5, trainer_count)
        
        # Daily visits (not all members come every day)
        daily_visit_rate = 0.35 * weekday_factor * seasonal_factor  # 35% base attendance
        daily_visitors = int(active_members * daily_visit_rate + np.random.normal(0, 5))
        daily_visitors = max(10, daily_visitors)
        
        # Marketing spend (varies by day and season)
        marketing_spend = daily_marketing_budget * seasonal_factor * (1 + np.random.uniform(-0.3, 0.3))
        
        # New member signups (higher on weekends and during peak seasons)
        signup_rate = 0.008 if day_of_week < 5 else 0.015  # Higher on weekends
        new_members = int(np.random.poisson(active_members * signup_rate * seasonal_factor))
        
        # Member churn (lower during peak seasons)
        churn_rate = 0.001 / seasonal_factor
        churned_members = int(np.random.poisson(active_members * churn_rate))
        
        # ===== PRODUCT/SERVICE REVENUE CALCULATIONS =====
        
        # 1. MEMBERSHIP REVENUE (daily proration of monthly fees)
        # Assume members pay $95/month on average
        monthly_membership_rate = 95
        membership_revenue = (active_members * monthly_membership_rate) / 30  # Daily average
        membership_revenue *= (1 + np.random.normal(0, 0.02))  # Small variation
        
        # 2. DROP-IN VISITS (non-members or day passes)
        dropin_rate = 25  # $25 per drop-in
        dropin_count = int(daily_visitors * 0.15 * weekday_factor)  # 15% are drop-ins
        dropin_revenue = dropin_count * dropin_rate
        
        # 3. GROUP FITNESS CLASSES
        # Different number of classes per day based on day of week
        if day_of_week < 5:  # Weekdays
            classes_per_day = 8
        elif day_of_week == 5:  # Saturday
            classes_per_day = 6
        else:  # Sunday
            classes_per_day = 4
        
        class_attendance = int(daily_visitors * 0.45)  # 45% attend classes
        class_fee = 15  # $15 per class
        class_revenue = class_attendance * class_fee * weekday_factor
        
        # 4. PERSONAL TRAINING SESSIONS
        # Average 4-8 sessions per trainer per day
        sessions_per_trainer = 4 if day_of_week == 6 else (6 if day_of_week == 5 else 7)
        pt_sessions = int(trainer_count * sessions_per_trainer * weekday_factor * seasonal_factor)
        pt_session_rate = 75  # $75 per session
        pt_revenue = pt_sessions * pt_session_rate
        
        # 5. RETAIL SALES (supplements, apparel, accessories)
        # Varies with foot traffic
        retail_per_visitor = 4.5  # Average $4.50 per visitor
        retail_revenue = daily_visitors * retail_per_visitor * (1 + np.random.uniform(-0.4, 0.6))
        
        # 6. SPA/WELLNESS SERVICES (massage, sauna, etc.)
        # Available mainly on weekdays and Saturdays
        if day_of_week < 6:
            spa_sessions = int(np.random.poisson(3 * weekday_factor))
            spa_rate = 80  # $80 per session
            spa_revenue = spa_sessions * spa_rate
        else:
            spa_revenue = 0
        
        # 7. JUICE BAR / CAFÉ
        # Varies with daily visitors
        juice_per_visitor = 3.5  # Average $3.50 per visitor
        juice_bar_customers = int(daily_visitors * 0.40)  # 40% buy something
        juice_bar_revenue = juice_bar_customers * juice_per_visitor
        
        # TOTAL REVENUE
        total_revenue = (
            membership_revenue +
            dropin_revenue +
            class_revenue +
            pt_revenue +
            retail_revenue +
            spa_revenue +
            juice_bar_revenue
        )
        
        # Add some realistic daily noise
        total_revenue *= (1 + np.random.normal(0, 0.05))
        
        # Append daily record
        data.append({
            'date': date,
            'total_revenue': round(total_revenue, 2),
            'membership_revenue': round(membership_revenue, 2),
            'dropin_revenue': round(dropin_revenue, 2),
            'class_revenue': round(class_revenue, 2),
            'pt_revenue': round(pt_revenue, 2),
            'retail_revenue': round(retail_revenue, 2),
            'spa_revenue': round(spa_revenue, 2),
            'juice_bar_revenue': round(juice_bar_revenue, 2),
            'member_count': active_members,
            'daily_visitors': daily_visitors,
            'staff_count': staff_count,
            'trainer_count': trainer_count,
            'marketing_spend': round(marketing_spend, 2),
            'class_count': classes_per_day,
            'new_members': new_members,
            'churned_members': churned_members,
            'day_of_week': day_of_week,
            'is_weekend': 1 if day_of_week >= 5 else 0,
            'is_monday': 1 if day_of_week == 0 else 0,
            'is_holiday_season': 1 if month in [11, 12] else 0,
            'is_new_year': 1 if month in [1, 2] else 0,
            'is_summer': 1 if month in [6, 7, 8] else 0
        })
    
    df = pd.DataFrame(data)
    
    # Add some special events/promotions randomly (10-15 days per year)
    special_event_days = np.random.choice(len(df), size=25, replace=False)
    df.loc[special_event_days, 'total_revenue'] *= 1.3
    df.loc[special_event_days, 'class_revenue'] *= 1.5
    df.loc[special_event_days, 'new_members'] += np.random.randint(3, 8, size=len(special_event_days))
    
    print(f"✅ Created {len(df)} days of sample data ({start_date} to {end_date})")
    print(f"\nData summary:")
    print(df.describe())
    
    print(f"\n📊 Revenue breakdown by product/service:")
    print(f"  - Membership revenue: ${df['membership_revenue'].sum():,.2f}")
    print(f"  - Class revenue: ${df['class_revenue'].sum():,.2f}")
    print(f"  - Personal training: ${df['pt_revenue'].sum():,.2f}")
    print(f"  - Drop-in visits: ${df['dropin_revenue'].sum():,.2f}")
    print(f"  - Retail sales: ${df['retail_revenue'].sum():,.2f}")
    print(f"  - Spa services: ${df['spa_revenue'].sum():,.2f}")
    print(f"  - Juice bar: ${df['juice_bar_revenue'].sum():,.2f}")
    print(f"  - TOTAL: ${df['total_revenue'].sum():,.2f}")
    
    return df


if __name__ == "__main__":
    """
    Example usage of the data preprocessing pipeline for daily fitness center data.
    """
    
    print("\n" + "="*60)
    print("FITNESS CENTER DATA PREPROCESSING PIPELINE - DAILY DATA")
    print("="*60)
    
    # Create sample daily data for last 2 years
    df = create_sample_data()
    
    # Save sample data
    df.to_csv('sample_fitness_data.csv', index=False)
    print("\n💾 Sample data saved to 'sample_fitness_data.csv'")
    
    # Initialize preprocessor
    preprocessor = FitnessDataPreprocessor()
    
    # Prepare features (using 'total_revenue' as target)
    X, y, feature_names = preprocessor.prepare_features(df, target_column='total_revenue')
    
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    print(f"\nNumber of features: {len(feature_names)}")
    
    print("\n📋 Feature names by category:")
    
    # Categorize features for better readability
    revenue_features = [f for f in feature_names if 'revenue' in f.lower()]
    lag_features = [f for f in feature_names if 'lag' in f.lower()]
    rolling_features = [f for f in feature_names if 'rolling' in f.lower()]
    date_features = [f for f in feature_names if any(x in f.lower() for x in ['month', 'quarter', 'year', 'day', 'weekend', 'holiday', 'summer'])]
    other_features = [f for f in feature_names if f not in revenue_features + lag_features + rolling_features + date_features]
    
    if revenue_features:
        print(f"\n  Revenue Features ({len(revenue_features)}):")
        for f in revenue_features[:10]:  # Show first 10
            print(f"    - {f}")
        if len(revenue_features) > 10:
            print(f"    ... and {len(revenue_features) - 10} more")
    
    if date_features:
        print(f"\n  Date Features ({len(date_features)}):")
        for f in date_features:
            print(f"    - {f}")
    
    if lag_features:
        print(f"\n  Lag Features ({len(lag_features)}):")
        for f in lag_features[:8]:  # Show first 8
            print(f"    - {f}")
        if len(lag_features) > 8:
            print(f"    ... and {len(lag_features) - 8} more")
    
    if rolling_features:
        print(f"\n  Rolling Features ({len(rolling_features)}):")
        for f in rolling_features[:8]:  # Show first 8
            print(f"    - {f}")
        if len(rolling_features) > 8:
            print(f"    ... and {len(rolling_features) - 8} more")
    
    if other_features:
        print(f"\n  Other Features ({len(other_features)}):")
        for f in other_features[:10]:  # Show first 10
            print(f"    - {f}")
        if len(other_features) > 10:
            print(f"    ... and {len(other_features) - 10} more")
    
    # Display sample of prepared data
    print("\n" + "="*60)
    print("SAMPLE OF PREPARED DATA (first 5 rows, selected columns)")
    print("="*60)
    # Show a subset of columns for readability
    display_cols = [col for col in X.columns[:15]]
    print(X[display_cols].head())
    
    print("\n" + "="*60)
    print("TARGET VALUES (TOTAL REVENUE - first 10 days)")
    print("="*60)
    print(y.head(10))
    print(f"\nRevenue statistics:")
    print(f"  Mean: ${y.mean():,.2f}")
    print(f"  Median: ${y.median():,.2f}")
    print(f"  Min: ${y.min():,.2f}")
    print(f"  Max: ${y.max():,.2f}")
    print(f"  Std: ${y.std():,.2f}")
    
    print("\n✅ Data preprocessing pipeline completed successfully!")
    print(f"📊 Ready for model training with {len(y)} daily records!")