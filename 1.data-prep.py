import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# 1. Load and filter data
df = pd.read_csv('data/dataset.csv')
frontend_df = df[df['Field'] == 'Front end developer'].copy()

# 2. Extract unique skills
all_skills = set()
frontend_df['Skills'].str.split(',').apply(lambda x: all_skills.update(x))
skills_list = sorted(all_skills)

# 3. Get unique years and sort
years = sorted(frontend_df['Year'].unique())

# 4. Build frequency matrix
freq_matrix = pd.DataFrame(0, index=years, columns=skills_list)

# Populate frequency matrix
for _, row in frontend_df.iterrows():
    year = row['Year']
    skills_in_job = [skill.strip() for skill in row['Skills'].split(',')]
    for skill in skills_in_job:
        freq_matrix.at[year, skill] += 1

# 5. Normalize to proportions
yearly_totals = frontend_df['Year'].value_counts().sort_index()
freq_matrix = freq_matrix.div(yearly_totals, axis=0)

# 6. Prepare feature matrix (X) and target variables (y)
X = np.array(years).reshape(-1, 1)  # Years as features
y = freq_matrix.values  # Skill frequencies as targets

# 7. Add trend features (optional enhancement)
for skill in skills_list:
    # Calculate year-over-year change
    freq_matrix[f'{skill}_change'] = freq_matrix[skill].diff().fillna(0)
    
    # Calculate 3-year moving average
    freq_matrix[f'{skill}_ma3'] = freq_matrix[skill].rolling(3).mean().fillna(0)

# 8. Create enhanced feature matrix (if using trend features)
X_enhanced = np.hstack([
    X,  # Original year feature
    freq_matrix[[f'{skill}_change' for skill in skills_list]].values,
    freq_matrix[[f'{skill}_ma3' for skill in skills_list]].values
])

# 9. Scale features (important for many models)
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
X_enhanced_scaled = scaler.fit_transform(X_enhanced)

# 10. Verify data preparation
print("Data Preparation Summary:")
print(f"Unique years: {years}")
print(f"Number of skills: {len(skills_list)}")
print(f"Feature matrix shape: {X.shape}")
print(f"Target matrix shape: {y.shape}")
print("\nSample of frequency matrix:")
print(freq_matrix.iloc[:3, :5])  # Show first 3 years and first 5 skills