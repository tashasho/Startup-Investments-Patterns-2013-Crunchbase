"""
Startup Investments Pattern Analysis
=====================================
This script analyzes the Crunchbase startup investments dataset to find
correlations, patterns, and derive insights using ML models.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, r2_score, mean_absolute_error
from sklearn.ensemble import GradientBoostingRegressor
import warnings
import os

warnings.filterwarnings('ignore')

# Set visualization style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Output directory
OUTPUT_DIR = '/Users/bhumikamarmat/Startup Investments Patterns 2013 Crunchbase/analysis_outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Data path
DATA_PATH = '/Users/bhumikamarmat/.cache/kagglehub/datasets/justinas/startup-investments/versions/1'

print("=" * 80)
print("STARTUP INVESTMENTS PATTERN ANALYSIS")
print("=" * 80)

# =============================================================================
# 1. LOAD DATA
# =============================================================================
print("\n📊 Loading datasets...")

objects = pd.read_csv(f'{DATA_PATH}/objects.csv', encoding='latin1', low_memory=False)
funding_rounds = pd.read_csv(f'{DATA_PATH}/funding_rounds.csv', encoding='latin1', low_memory=False)
investments = pd.read_csv(f'{DATA_PATH}/investments.csv', encoding='latin1', low_memory=False)
acquisitions = pd.read_csv(f'{DATA_PATH}/acquisitions.csv', encoding='latin1', low_memory=False)
ipos = pd.read_csv(f'{DATA_PATH}/ipos.csv', encoding='latin1', low_memory=False)
offices = pd.read_csv(f'{DATA_PATH}/offices.csv', encoding='latin1', low_memory=False)
milestones = pd.read_csv(f'{DATA_PATH}/milestones.csv', encoding='latin1', low_memory=False)
relationships = pd.read_csv(f'{DATA_PATH}/relationships.csv', encoding='latin1', low_memory=False)

print(f"  Objects: {len(objects):,} rows")
print(f"  Funding Rounds: {len(funding_rounds):,} rows")
print(f"  Investments: {len(investments):,} rows")
print(f"  Acquisitions: {len(acquisitions):,} rows")
print(f"  IPOs: {len(ipos):,} rows")

# =============================================================================
# 2. DATA PREPROCESSING
# =============================================================================
print("\n🔧 Preprocessing data...")

# Filter to companies only
companies = objects[objects['entity_type'] == 'Company'].copy()
print(f"  Total Companies: {len(companies):,}")

# Convert dates
date_cols = ['founded_at', 'closed_at', 'first_funding_at', 'last_funding_at']
for col in date_cols:
    companies[col] = pd.to_datetime(companies[col], errors='coerce')

# Create target variable: Success indicator
# Success = IPO or Acquired or still Operating with funding
acquired_ids = set(acquisitions['acquired_object_id'].dropna())
ipo_ids = set(ipos['object_id'].dropna())

def determine_success(row):
    obj_id = row['id']
    if obj_id in ipo_ids:
        return 'IPO'
    elif obj_id in acquired_ids:
        return 'Acquired'
    elif row['status'] == 'operating' and row['funding_total_usd'] and row['funding_total_usd'] > 0:
        return 'Operating_Funded'
    elif row['status'] == 'closed':
        return 'Closed'
    else:
        return 'Other'

companies['outcome'] = companies.apply(determine_success, axis=1)
print(f"\n📈 Outcome Distribution:")
print(companies['outcome'].value_counts())

# =============================================================================
# 3. FEATURE ENGINEERING
# =============================================================================
print("\n🛠️ Engineering features...")

# Category counts
funding_counts = funding_rounds.groupby('object_id').agg({
    'id': 'count',
    'raised_amount_usd': ['sum', 'mean', 'max'],
    'pre_money_valuation_usd': 'max',
    'post_money_valuation_usd': 'max',
    'participants': 'sum'
}).reset_index()
funding_counts.columns = ['object_id', 'num_funding_rounds', 'total_raised_usd', 
                          'avg_raise_usd', 'max_raise_usd', 'max_pre_money_val',
                          'max_post_money_val', 'total_participants']

# Funding round type counts
round_types = funding_rounds.groupby(['object_id', 'funding_round_type']).size().unstack(fill_value=0)
round_types = round_types.add_prefix('rounds_')
round_types = round_types.reset_index()

# Investment counts (as company being funded)
investment_counts = investments.groupby('funded_object_id').size().reset_index(name='num_investors')

# Milestone counts
milestone_counts = milestones.groupby('object_id').size().reset_index(name='num_milestones')

# Office counts
office_counts = offices.groupby('object_id').size().reset_index(name='num_offices')

# Relationship counts
relationship_counts = relationships.groupby('relationship_object_id').size().reset_index(name='num_relationships')

# Merge all features
companies = companies.merge(funding_counts, left_on='id', right_on='object_id', how='left', suffixes=('', '_fund'))
companies = companies.merge(round_types, left_on='id', right_on='object_id', how='left', suffixes=('', '_rt'))
companies = companies.merge(investment_counts, left_on='id', right_on='funded_object_id', how='left')
companies = companies.merge(milestone_counts, left_on='id', right_on='object_id', how='left', suffixes=('', '_mile'))
companies = companies.merge(office_counts, left_on='id', right_on='object_id', how='left', suffixes=('', '_off'))
companies = companies.merge(relationship_counts, left_on='id', right_on='relationship_object_id', how='left')

# Calculate derived features
companies['founded_year'] = companies['founded_at'].dt.year
companies['days_to_first_funding'] = (companies['first_funding_at'] - companies['founded_at']).dt.days
companies['funding_duration_days'] = (companies['last_funding_at'] - companies['first_funding_at']).dt.days
companies['company_age_days'] = (pd.Timestamp('2013-12-31') - companies['founded_at']).dt.days  # Dataset is from 2013

# Fill NaN with 0 for count/amount features
fill_zero_cols = ['num_funding_rounds', 'total_raised_usd', 'avg_raise_usd', 'max_raise_usd',
                  'num_investors', 'num_milestones', 'num_offices', 'num_relationships',
                  'total_participants', 'max_pre_money_val', 'max_post_money_val']
for col in fill_zero_cols:
    if col in companies.columns:
        companies[col] = companies[col].fillna(0)

# Fill round type columns
round_cols = [c for c in companies.columns if c.startswith('rounds_')]
for col in round_cols:
    companies[col] = companies[col].fillna(0)

print(f"  Features created: {len([c for c in companies.columns if c not in objects.columns])}")

# =============================================================================
# 4. EXPLORATORY DATA ANALYSIS
# =============================================================================
print("\n📊 Performing Exploratory Data Analysis...")

# 4.1 Funding by Category
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Top categories by funding
category_funding = companies.groupby('category_code')['total_raised_usd'].sum().sort_values(ascending=False).head(15)
ax1 = axes[0, 0]
category_funding.plot(kind='barh', ax=ax1, color=sns.color_palette('viridis', 15))
ax1.set_title('Total Funding by Category (Top 15)', fontsize=14, fontweight='bold')
ax1.set_xlabel('Total Raised (USD)')
ax1.invert_yaxis()

# Outcome distribution by category
ax2 = axes[0, 1]
top_categories = companies['category_code'].value_counts().head(10).index
cat_outcome = companies[companies['category_code'].isin(top_categories)].groupby(['category_code', 'outcome']).size().unstack(fill_value=0)
cat_outcome_pct = cat_outcome.div(cat_outcome.sum(axis=1), axis=0)
cat_outcome_pct.plot(kind='bar', stacked=True, ax=ax2, colormap='Set2')
ax2.set_title('Outcome Distribution by Category (Top 10)', fontsize=14, fontweight='bold')
ax2.set_xlabel('Category')
ax2.set_ylabel('Proportion')
ax2.legend(title='Outcome', bbox_to_anchor=(1.02, 1))
ax2.tick_params(axis='x', rotation=45)

# Funding rounds vs outcome
ax3 = axes[1, 0]
companies_with_funding = companies[companies['num_funding_rounds'] > 0]
sns.boxplot(data=companies_with_funding, x='outcome', y='num_funding_rounds', ax=ax3, palette='Set3')
ax3.set_title('Number of Funding Rounds by Outcome', fontsize=14, fontweight='bold')
ax3.set_ylabel('Number of Funding Rounds')
ax3.tick_params(axis='x', rotation=45)

# Geographic distribution
ax4 = axes[1, 1]
country_counts = companies['country_code'].value_counts().head(10)
country_counts.plot(kind='bar', ax=ax4, color=sns.color_palette('coolwarm', 10))
ax4.set_title('Top 10 Countries by Number of Companies', fontsize=14, fontweight='bold')
ax4.set_xlabel('Country')
ax4.set_ylabel('Number of Companies')
ax4.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/01_eda_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✅ Saved: 01_eda_overview.png")

# 4.2 Correlation Analysis
numerical_cols = ['num_funding_rounds', 'total_raised_usd', 'avg_raise_usd', 'max_raise_usd',
                  'num_investors', 'num_milestones', 'num_offices', 'num_relationships',
                  'funding_rounds', 'invested_companies', 'milestones', 'relationships',
                  'company_age_days', 'days_to_first_funding', 'funding_duration_days']
numerical_cols = [c for c in numerical_cols if c in companies.columns]

# Calculate correlation matrix
corr_data = companies[numerical_cols].copy()
corr_matrix = corr_data.corr()

plt.figure(figsize=(14, 12))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r', 
            center=0, square=True, linewidths=0.5, cbar_kws={'shrink': 0.7})
plt.title('Correlation Matrix of Numerical Features', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/02_correlation_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✅ Saved: 02_correlation_matrix.png")

# =============================================================================
# 5. MACHINE LEARNING MODELS
# =============================================================================
print("\n🤖 Training Machine Learning Models...")

# 5.1 Prepare data for ML
ml_features = ['num_funding_rounds', 'total_raised_usd', 'avg_raise_usd', 'max_raise_usd',
               'num_investors', 'num_milestones', 'num_offices', 'num_relationships',
               'company_age_days', 'days_to_first_funding', 'funding_duration_days']
ml_features = [c for c in ml_features if c in companies.columns]

# Add round type features
round_type_cols = [c for c in companies.columns if c.startswith('rounds_')]
ml_features.extend(round_type_cols)

# Encode category
le_category = LabelEncoder()
companies['category_encoded'] = le_category.fit_transform(companies['category_code'].fillna('unknown'))
ml_features.append('category_encoded')

# Encode country
le_country = LabelEncoder()
companies['country_encoded'] = le_country.fit_transform(companies['country_code'].fillna('unknown'))
ml_features.append('country_encoded')

# Binary success indicator (IPO or Acquired = success)
companies['is_successful'] = companies['outcome'].isin(['IPO', 'Acquired']).astype(int)

# Filter companies with valid data
# Note: total_raised_usd is already in ml_features, so we don't add it again
ml_data = companies[ml_features + ['is_successful', 'outcome']].dropna()
print(f"  Dataset size for ML: {len(ml_data):,} companies")

# =============================================================================
# 5.2 SUCCESS PREDICTION MODEL (Classification)
# =============================================================================
print("\n📌 Model 1: Success Prediction (Classification)")

X = ml_data[ml_features]
y = ml_data['is_successful']

# Handle any remaining NaN
X = X.fillna(0)
X = X.replace([np.inf, -np.inf], 0)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
rf_clf.fit(X_train_scaled, y_train)
rf_pred = rf_clf.predict(X_test_scaled)

print(f"  Random Forest Accuracy: {rf_clf.score(X_test_scaled, y_test):.4f}")

# Train Gradient Boosting Classifier
gb_clf2 = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_clf2.fit(X_train_scaled, y_train)
gb_pred2 = gb_clf2.predict(X_test_scaled)

print(f"  Gradient Boosting Accuracy: {gb_clf2.score(X_test_scaled, y_test):.4f}")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': X.columns.tolist(),
    'rf_importance': rf_clf.feature_importances_,
    'gb_importance': gb_clf2.feature_importances_
}).sort_values('rf_importance', ascending=False)

print("\n  Top 10 Features for Success Prediction:")
print(feature_importance.head(10).to_string(index=False))

# Plot feature importance
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

ax1 = axes[0]
top_features = feature_importance.head(15)
ax1.barh(range(len(top_features)), top_features['rf_importance'], color='steelblue')
ax1.set_yticks(range(len(top_features)))
ax1.set_yticklabels(top_features['feature'])
ax1.set_xlabel('Importance')
ax1.set_title('Random Forest Feature Importance\n(Success Prediction)', fontsize=14, fontweight='bold')
ax1.invert_yaxis()

ax2 = axes[1]
ax2.barh(range(len(top_features)), top_features['gb_importance'], color='darkorange')
ax2.set_yticks(range(len(top_features)))
ax2.set_yticklabels(top_features['feature'])
ax2.set_xlabel('Importance')
ax2.set_title('Gradient Boosting Feature Importance\n(Success Prediction)', fontsize=14, fontweight='bold')
ax2.invert_yaxis()

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/03_success_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✅ Saved: 03_success_feature_importance.png")

# =============================================================================
# 5.3 FUNDING AMOUNT PREDICTION (Regression)
# =============================================================================
print("\n📌 Model 2: Funding Amount Prediction (Regression)")

# Filter companies with funding
funded_data = ml_data[ml_data['total_raised_usd'] > 0].copy()
X_fund = funded_data[ml_features].drop(columns=['total_raised_usd'] if 'total_raised_usd' in ml_features else [])
y_fund = np.log1p(funded_data['total_raised_usd'])  # Log transform

# Handle inf and nan
X_fund = X_fund.fillna(0)
X_fund = X_fund.replace([np.inf, -np.inf], 0)

X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(X_fund, y_fund, test_size=0.2, random_state=42)

# Scale
scaler_f = StandardScaler()
X_train_f_scaled = scaler_f.fit_transform(X_train_f)
X_test_f_scaled = scaler_f.transform(X_test_f)

# Train Random Forest Regressor
rf_reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_reg.fit(X_train_f_scaled, y_train_f)
rf_pred_f = rf_reg.predict(X_test_f_scaled)

print(f"  Random Forest R² Score: {r2_score(y_test_f, rf_pred_f):.4f}")
print(f"  Random Forest MAE (log scale): {mean_absolute_error(y_test_f, rf_pred_f):.4f}")

# Gradient Boosting Regressor
gb_reg = GradientBoostingRegressor(n_estimators=100, random_state=42)
gb_reg.fit(X_train_f_scaled, y_train_f)
gb_pred_f = gb_reg.predict(X_test_f_scaled)

print(f"  Gradient Boosting R² Score: {r2_score(y_test_f, gb_pred_f):.4f}")
print(f"  Gradient Boosting MAE (log scale): {mean_absolute_error(y_test_f, gb_pred_f):.4f}")

# Actual vs Predicted plot
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax1 = axes[0]
ax1.scatter(y_test_f, rf_pred_f, alpha=0.3, s=10)
ax1.plot([y_test_f.min(), y_test_f.max()], [y_test_f.min(), y_test_f.max()], 'r--', lw=2)
ax1.set_xlabel('Actual (log scale)')
ax1.set_ylabel('Predicted (log scale)')
ax1.set_title(f'Random Forest: Actual vs Predicted\nR² = {r2_score(y_test_f, rf_pred_f):.4f}', fontsize=14, fontweight='bold')

ax2 = axes[1]
ax2.scatter(y_test_f, gb_pred_f, alpha=0.3, s=10)
ax2.plot([y_test_f.min(), y_test_f.max()], [y_test_f.min(), y_test_f.max()], 'r--', lw=2)
ax2.set_xlabel('Actual (log scale)')
ax2.set_ylabel('Predicted (log scale)')
ax2.set_title(f'Gradient Boosting: Actual vs Predicted\nR² = {r2_score(y_test_f, gb_pred_f):.4f}', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/04_funding_prediction.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✅ Saved: 04_funding_prediction.png")

# =============================================================================
# 5.4 COMPANY CLUSTERING
# =============================================================================
print("\n📌 Model 3: Company Clustering (Unsupervised)")

# Prepare clustering data
cluster_features = ['num_funding_rounds', 'total_raised_usd', 'num_investors', 
                    'num_milestones', 'num_offices', 'company_age_days']
cluster_features = [c for c in cluster_features if c in ml_data.columns]

cluster_data = ml_data[cluster_features].copy()
cluster_data = cluster_data.fillna(0)
cluster_data = cluster_data.replace([np.inf, -np.inf], 0)

# Scale for clustering
scaler_c = StandardScaler()
cluster_scaled = scaler_c.fit_transform(cluster_data)

# PCA for visualization
pca = PCA(n_components=2)
cluster_pca = pca.fit_transform(cluster_scaled)

# Elbow method
inertias = []
K_range = range(2, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(cluster_scaled)
    inertias.append(kmeans.inertia_)

# Choose optimal k=5
optimal_k = 5
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
cluster_labels = kmeans_final.fit_predict(cluster_scaled)

# Add cluster labels
ml_data_cluster = ml_data.copy()
ml_data_cluster['cluster'] = cluster_labels

# Cluster analysis
print(f"\n  Cluster Distribution:")
print(ml_data_cluster['cluster'].value_counts().sort_index())

print("\n  Cluster Characteristics (Mean Values):")
cluster_means = ml_data_cluster.groupby('cluster')[cluster_features].mean()
print(cluster_means.to_string())

# Visualize clusters
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Elbow plot
ax1 = axes[0]
ax1.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
ax1.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal K={optimal_k}')
ax1.set_xlabel('Number of Clusters (K)')
ax1.set_ylabel('Inertia')
ax1.set_title('Elbow Method for Optimal K', fontsize=14, fontweight='bold')
ax1.legend()

# PCA scatter
ax2 = axes[1]
scatter = ax2.scatter(cluster_pca[:, 0], cluster_pca[:, 1], c=cluster_labels, cmap='viridis', alpha=0.5, s=20)
ax2.set_xlabel('PC1')
ax2.set_ylabel('PC2')
ax2.set_title('Company Clusters (PCA Visualization)', fontsize=14, fontweight='bold')
plt.colorbar(scatter, ax=ax2, label='Cluster')

# Cluster means radar
ax3 = axes[2]
cluster_means_normalized = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())
cluster_means_normalized.T.plot(kind='bar', ax=ax3, colormap='Set2')
ax3.set_xlabel('Feature')
ax3.set_ylabel('Normalized Value')
ax3.set_title('Cluster Profiles (Normalized)', fontsize=14, fontweight='bold')
ax3.tick_params(axis='x', rotation=45)
ax3.legend(title='Cluster', bbox_to_anchor=(1.02, 1))

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/05_clustering_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✅ Saved: 05_clustering_analysis.png")

# =============================================================================
# 5.5 OUTCOME PREDICTION (Multi-class)
# =============================================================================
print("\n📌 Model 4: Outcome Prediction (Multi-class)")

# Filter for main outcomes
main_outcomes = ['IPO', 'Acquired', 'Operating_Funded', 'Closed']
outcome_data = ml_data[ml_data['outcome'].isin(main_outcomes)].copy()

X_out = outcome_data[ml_features].fillna(0).replace([np.inf, -np.inf], 0)
y_out = LabelEncoder().fit_transform(outcome_data['outcome'])

X_train_o, X_test_o, y_train_o, y_test_o = train_test_split(X_out, y_out, test_size=0.2, random_state=42, stratify=y_out)

scaler_o = StandardScaler()
X_train_o_scaled = scaler_o.fit_transform(X_train_o)
X_test_o_scaled = scaler_o.transform(X_test_o)

# Gradient Boosting
gb_clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_clf.fit(X_train_o_scaled, y_train_o)
gb_pred = gb_clf.predict(X_test_o_scaled)

print(f"  Gradient Boosting Accuracy: {gb_clf.score(X_test_o_scaled, y_test_o):.4f}")

# Confusion matrix
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test_o, gb_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=main_outcomes, yticklabels=main_outcomes)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Outcome Prediction Confusion Matrix\n(Gradient Boosting)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/06_outcome_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✅ Saved: 06_outcome_confusion_matrix.png")

# =============================================================================
# 6. PATTERN ANALYSIS & INSIGHTS
# =============================================================================
print("\n🔍 Deriving Patterns and Insights...")

# 6.1 Success factors analysis
success_comparison = companies.groupby('is_successful').agg({
    'num_funding_rounds': 'mean',
    'total_raised_usd': 'mean',
    'num_investors': 'mean',
    'num_milestones': 'mean',
    'num_offices': 'mean',
    'num_relationships': 'mean',
    'company_age_days': 'mean'
}).T

success_comparison.columns = ['Not Successful', 'Successful']
success_comparison['Ratio'] = success_comparison['Successful'] / success_comparison['Not Successful'].replace(0, 1)

print("\n  Successful vs Not Successful Companies:")
print(success_comparison.round(2).to_string())

# 6.2 Category success rates
category_success = companies.groupby('category_code').agg({
    'is_successful': ['mean', 'sum', 'count'],
    'total_raised_usd': 'mean'
}).round(3)
category_success.columns = ['success_rate', 'success_count', 'total_count', 'avg_funding']
category_success = category_success[category_success['total_count'] >= 50].sort_values('success_rate', ascending=False)

print("\n  Top 10 Categories by Success Rate (min 50 companies):")
print(category_success.head(10).to_string())

# 6.3 Country success rates
country_success = companies.groupby('country_code').agg({
    'is_successful': ['mean', 'sum', 'count'],
    'total_raised_usd': 'mean'
}).round(3)
country_success.columns = ['success_rate', 'success_count', 'total_count', 'avg_funding']
country_success = country_success[country_success['total_count'] >= 100].sort_values('success_rate', ascending=False)

print("\n  Top 10 Countries by Success Rate (min 100 companies):")
print(country_success.head(10).to_string())

# 6.4 Funding round patterns
round_type_success = funding_rounds.merge(
    companies[['id', 'is_successful']], 
    left_on='object_id', 
    right_on='id', 
    how='inner'
)
round_success = round_type_success.groupby('funding_round_type').agg({
    'is_successful': 'mean',
    'raised_amount_usd': 'mean',
    'id_x': 'count'
}).round(3)
round_success.columns = ['success_rate', 'avg_raised', 'count']
round_success = round_success[round_success['count'] >= 100].sort_values('success_rate', ascending=False)

print("\n  Funding Round Types by Success Rate:")
print(round_success.to_string())

# 6.5 Time-based patterns
valid_founded = companies[companies['founded_year'].between(1990, 2013)]
year_success = valid_founded.groupby('founded_year').agg({
    'is_successful': ['mean', 'count'],
    'total_raised_usd': 'mean'
}).round(3)
year_success.columns = ['success_rate', 'count', 'avg_funding']

# =============================================================================
# 7. VISUALIZATION SUMMARY
# =============================================================================
print("\n📈 Creating Summary Visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(16, 14))

# 7.1 Success rate by category
ax1 = axes[0, 0]
top_cat_success = category_success.head(12)
ax1.barh(range(len(top_cat_success)), top_cat_success['success_rate'], color='seagreen')
ax1.set_yticks(range(len(top_cat_success)))
ax1.set_yticklabels(top_cat_success.index)
ax1.set_xlabel('Success Rate')
ax1.set_title('Success Rate by Category\n(Top 12, min 50 companies)', fontsize=14, fontweight='bold')
ax1.invert_yaxis()

# 7.2 Success rate by country
ax2 = axes[0, 1]
top_country_success = country_success.head(12)
ax2.barh(range(len(top_country_success)), top_country_success['success_rate'], color='royalblue')
ax2.set_yticks(range(len(top_country_success)))
ax2.set_yticklabels(top_country_success.index)
ax2.set_xlabel('Success Rate')
ax2.set_title('Success Rate by Country\n(Top 12, min 100 companies)', fontsize=14, fontweight='bold')
ax2.invert_yaxis()

# 7.3 Success rate over time
ax3 = axes[1, 0]
ax3.plot(year_success.index, year_success['success_rate'], 'b-o', linewidth=2, markersize=6)
ax3.fill_between(year_success.index, year_success['success_rate'], alpha=0.3)
ax3.set_xlabel('Founded Year')
ax3.set_ylabel('Success Rate')
ax3.set_title('Success Rate by Company Founded Year', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)

# 7.4 Success factors comparison
ax4 = axes[1, 1]
success_ratio = success_comparison['Ratio'].sort_values(ascending=True)
colors = ['green' if v > 1 else 'red' for v in success_ratio]
ax4.barh(range(len(success_ratio)), success_ratio, color=colors)
ax4.axvline(x=1, color='black', linestyle='--', linewidth=2)
ax4.set_yticks(range(len(success_ratio)))
ax4.set_yticklabels(success_ratio.index)
ax4.set_xlabel('Ratio (Successful / Not Successful)')
ax4.set_title('Success Factor Ratios\nGreen = higher in successful companies', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/07_success_patterns.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✅ Saved: 07_success_patterns.png")

# =============================================================================
# 8. SAVE RESULTS
# =============================================================================
print("\n💾 Saving Results...")

# Save feature importance
feature_importance.to_csv(f'{OUTPUT_DIR}/feature_importance.csv', index=False)
print(f"  ✅ Saved: feature_importance.csv")

# Save cluster profiles
cluster_means.to_csv(f'{OUTPUT_DIR}/cluster_profiles.csv')
print(f"  ✅ Saved: cluster_profiles.csv")

# Save success analysis
category_success.to_csv(f'{OUTPUT_DIR}/category_success_rates.csv')
country_success.to_csv(f'{OUTPUT_DIR}/country_success_rates.csv')
print(f"  ✅ Saved: category_success_rates.csv, country_success_rates.csv")

# Save model predictions summary
model_summary = pd.DataFrame({
    'Model': ['Random Forest (Classification)', 'Gradient Boosting (Classification)', 
              'Random Forest (Regression)', 'Gradient Boosting (Regression)',
              'Gradient Boosting (Multi-class)'],
    'Task': ['Success Prediction', 'Success Prediction',
             'Funding Prediction', 'Funding Prediction',
             'Outcome Prediction'],
    'Metric': ['Accuracy', 'Accuracy', 'R² Score', 'R² Score', 'Accuracy'],
    'Score': [rf_clf.score(X_test_scaled, y_test), gb_clf2.score(X_test_scaled, y_test),
              r2_score(y_test_f, rf_pred_f), r2_score(y_test_f, gb_pred_f),
              gb_clf.score(X_test_o_scaled, y_test_o)]
})
model_summary.to_csv(f'{OUTPUT_DIR}/model_performance.csv', index=False)
print(f"  ✅ Saved: model_performance.csv")

# =============================================================================
# 9. SUMMARY REPORT
# =============================================================================
print("\n" + "=" * 80)
print("📋 ANALYSIS SUMMARY REPORT")
print("=" * 80)

print(f"""
DATASET OVERVIEW:
- Total Companies Analyzed: {len(companies):,}
- Companies with Funding Data: {len(companies[companies['total_raised_usd'] > 0]):,}
- Dataset timeframe: ~2005-2013 (primarily)

OUTCOME DISTRIBUTION:
{companies['outcome'].value_counts().to_string()}

KEY FINDINGS:

1. SUCCESS PREDICTORS (Top 5 Features):
{feature_importance[['feature', 'rf_importance']].head(5).to_string(index=False)}

2. MODEL PERFORMANCE:
   - Success Prediction (Binary): 
     • Random Forest: {rf_clf.score(X_test_scaled, y_test):.2%}
     • Gradient Boosting: {gb_clf2.score(X_test_scaled, y_test):.2%}
   
   - Funding Amount Prediction:
     • Random Forest R²: {r2_score(y_test_f, rf_pred_f):.4f}
     • Gradient Boosting R²: {r2_score(y_test_f, gb_pred_f):.4f}

3. TOP CATEGORIES BY SUCCESS RATE:
{category_success.head(5)[['success_rate', 'total_count']].to_string()}

4. TOP COUNTRIES BY SUCCESS RATE:
{country_success.head(5)[['success_rate', 'total_count']].to_string()}

5. COMPANY CLUSTERS IDENTIFIED: {optimal_k}
   Clusters range from early-stage startups with minimal funding 
   to mature companies with multiple funding rounds and offices.

6. SUCCESS FACTOR RATIOS (Successful vs Not):
   - Total Raised: {success_comparison.loc['total_raised_usd', 'Ratio']:.1f}x more
   - Funding Rounds: {success_comparison.loc['num_funding_rounds', 'Ratio']:.1f}x more
   - Investors: {success_comparison.loc['num_investors', 'Ratio']:.1f}x more
   - Milestones: {success_comparison.loc['num_milestones', 'Ratio']:.1f}x more

OUTPUT FILES GENERATED:
- 01_eda_overview.png (EDA visualizations)
- 02_correlation_matrix.png (Feature correlations)
- 03_success_feature_importance.png (ML feature importance)
- 04_funding_prediction.png (Regression results)
- 05_clustering_analysis.png (K-means clustering)
- 06_outcome_confusion_matrix.png (Multi-class classification)
- 07_success_patterns.png (Success pattern summary)
- feature_importance.csv
- cluster_profiles.csv
- category_success_rates.csv
- country_success_rates.csv  
- model_performance.csv
""")

print("=" * 80)
print("✅ Analysis Complete!")
print("=" * 80)
