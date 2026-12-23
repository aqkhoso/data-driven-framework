import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
import pickle
import joblib
import warnings
from datetime import datetime
import os
warnings.filterwarnings('ignore')

# =============================================================================
# CREATE DIRECTORY FOR TIFF IMAGES
# =============================================================================

# Create directory for TIFF images
tiff_dir = 'tiff_images'
os.makedirs(tiff_dir, exist_ok=True)
print(f"Created directory for TIFF images: {tiff_dir}")

# =============================================================================
# DATA LOADING AND PREPARATION
# =============================================================================

print("="*80)
print("IMPINGING JET FLUID ANALYSIS - MACHINE LEARNING TRAINING")
print("="*80)

# Load the dataset
df = pd.read_csv('IJF.csv')

print("Dataset Overview:")
print(f"Shape: {df.shape}")
print(f"Configurations: {df['Configuration'].unique()}")
print(f"PPI values: {df['PPI'].unique()}")
print(f"Thickness values: {df['Thickness_mm'].unique()}")
print(f"Re range: {df['Re'].min()} to {df['Re'].max()}")

# Prepare features and target
features = ['PPI', 'Thickness_mm', 'Re', 'Re_log', 'PPI_Thickness_Interaction', 'Surface_Density']
X = df[features]
y = df['Nu']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=df['Configuration'])

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# =============================================================================
# MODEL DEFINITIONS AND TRAINING
# =============================================================================

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'Support Vector Regression': SVR(kernel='rbf', C=1.0),
    'Neural Network': MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeRegressor(random_state=42)
}

results = {}
predictions = {}

print("\nTraining Models...")
print("-" * 50)

for name, model in models.items():
    print(f"Training {name}...")
    
    # Train model
    if name in ['Support Vector Regression', 'Neural Network']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    # Calculate metrics
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    results[name] = {
        'R2': r2,
        'MAPE': mape,
        'MAE': mae,
        'RMSE': rmse
    }
    
    predictions[name] = y_pred
    
    print(f"{name}: R² = {r2:.4f}, MAPE = {mape:.2f}%")

# =============================================================================
# VISUALIZATION AND ANALYSIS
# =============================================================================

# Add predictions to test data
test_data = X_test.copy()
test_data['Actual_Nu'] = y_test.values
test_data['Configuration'] = df.loc[X_test.index, 'Configuration']

for name in models.keys():
    test_data[f'{name}_Predicted'] = predictions[name]

# Find best model
best_model_name = max(results.items(), key=lambda x: x[1]['R2'])[0]
y_pred_best = predictions[best_model_name]
test_data['Best_Model_Predicted'] = y_pred_best

# Define configuration colors and markers
configurations = df['Configuration'].unique()
colors = plt.cm.Set1(np.linspace(0, 1, len(configurations)))
markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h']
config_styles = {config: {'color': colors[i], 'marker': markers[i % len(markers)]} 
                for i, config in enumerate(configurations)}

# Visualization 1: Actual vs Predicted Scatter Plots with Configuration Details
fig, axes = plt.subplots(2, 3, figsize=(24, 16))
axes = axes.ravel()
model_names = list(models.keys())

for i, (name, ax) in enumerate(zip(model_names, axes)):
    y_pred = predictions[name]
    
    # Plot each configuration separately with different markers and colors
    for config in configurations:
        config_mask = test_data['Configuration'] == config
        style = config_styles[config]
        ax.scatter(y_test[config_mask], y_pred[config_mask], 
                  c=[style['color']], marker=style['marker'], 
                  label=config, alpha=0.8, s=80, edgecolors='black', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=3, alpha=0.8, label='Perfect Prediction')
    
    # Metrics
    r2 = results[name]['R2']
    mape = results[name]['MAPE']
    
    ax.text(0.05, 0.95, f'R² = {r2:.4f}\nMAPE = {mape:.2f}%', 
            transform=ax.transAxes, fontsize=14, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    ax.set_xlabel('Actual Nu', fontsize=14, fontweight='bold')
    ax.set_ylabel('Predicted Nu', fontsize=14, fontweight='bold')
    ax.set_title(f'{name}', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc='lower right')

plt.tight_layout()
plt.savefig(f'{tiff_dir}/model_comparison_scatter.tiff', dpi=300, bbox_inches='tight', format='tiff')
plt.savefig(f'{tiff_dir}/model_comparison_scatter.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 2: Individual Configuration Analysis for Best Model
fig, axes = plt.subplots(2, 3, figsize=(24, 16))
axes = axes.ravel()

for i, config in enumerate(configurations):
    ax = axes[i]
    config_data = test_data[test_data['Configuration'] == config]
    
    # Scatter plot with Re coloring
    scatter = ax.scatter(config_data['Actual_Nu'], config_data['Best_Model_Predicted'], 
                       c=config_data['Re'], cmap='plasma', alpha=0.8, s=80)
    
    min_val = min(config_data['Actual_Nu'].min(), config_data['Best_Model_Predicted'].min())
    max_val = max(config_data['Actual_Nu'].max(), config_data['Best_Model_Predicted'].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=3, alpha=0.8, label='Perfect Prediction')
    
    # Calculate metrics for this configuration
    r2_config = r2_score(config_data['Actual_Nu'], config_data['Best_Model_Predicted'])
    mape_config = np.mean(np.abs((config_data['Actual_Nu'] - config_data['Best_Model_Predicted']) / config_data['Actual_Nu'])) * 100
    
    ax.text(0.05, 0.95, f'R² = {r2_config:.4f}\nMAPE = {mape_config:.2f}%', 
            transform=ax.transAxes, fontsize=13, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    ax.set_xlabel('Actual Nu', fontsize=14, fontweight='bold')
    ax.set_ylabel('Predicted Nu', fontsize=14, fontweight='bold')
    ax.set_title(f'{config}\nBest Model: {best_model_name}', fontsize=15, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12)
    
    # Add colorbar for Reynolds number
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Reynolds Number (Re)', rotation=270, labelpad=20, fontsize=12)

# Remove empty subplots if any
for i in range(len(configurations), 6):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.savefig(f'{tiff_dir}/configuration_wise_analysis.tiff', dpi=300, bbox_inches='tight', format='tiff')
plt.savefig(f'{tiff_dir}/configuration_wise_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 3: Model Performance Comparison
fig, axes = plt.subplots(2, 2, figsize=(20, 16))

models_list = list(results.keys())
r2_scores = [results[model]['R2'] for model in models_list]
mape_scores = [results[model]['MAPE'] for model in models_list]
rmse_scores = [results[model]['RMSE'] for model in models_list]

# R² Scores
bars1 = axes[0,0].bar(models_list, r2_scores, color='skyblue', alpha=0.8, edgecolor='black')
axes[0,0].set_title('Model Performance: R² Scores', fontsize=16, fontweight='bold')
axes[0,0].set_ylabel('R² Score', fontsize=14, fontweight='bold')
axes[0,0].tick_params(axis='x', rotation=45, labelsize=12)
axes[0,0].tick_params(axis='y', labelsize=12)
for bar, score in zip(bars1, r2_scores):
    axes[0,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                  f'{score:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

# MAPE Scores
bars2 = axes[0,1].bar(models_list, mape_scores, color='lightcoral', alpha=0.8, edgecolor='black')
axes[0,1].set_title('Model Performance: MAPE (%)', fontsize=16, fontweight='bold')
axes[0,1].set_ylabel('Mean Absolute Percentage Error (%)', fontsize=14, fontweight='bold')
axes[0,1].tick_params(axis='x', rotation=45, labelsize=12)
axes[0,1].tick_params(axis='y', labelsize=12)
for bar, score in zip(bars2, mape_scores):
    axes[0,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                  f'{score:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

# RMSE Scores
bars3 = axes[1,0].bar(models_list, rmse_scores, color='lightgreen', alpha=0.8, edgecolor='black')
axes[1,0].set_title('Model Performance: RMSE', fontsize=16, fontweight='bold')
axes[1,0].set_ylabel('Root Mean Square Error', fontsize=14, fontweight='bold')
axes[1,0].tick_params(axis='x', rotation=45, labelsize=12)
axes[1,0].tick_params(axis='y', labelsize=12)
for bar, score in zip(bars3, rmse_scores):
    axes[1,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                  f'{score:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

# Overall Performance
performance_score = [(1 - mape/100) * r2 for mape, r2 in zip(mape_scores, r2_scores)]
bars4 = axes[1,1].bar(models_list, performance_score, color='gold', alpha=0.8, edgecolor='black')
axes[1,1].set_title('Overall Performance Score\n(R² × (1 - MAPE/100))', fontsize=16, fontweight='bold')
axes[1,1].set_ylabel('Performance Score', fontsize=14, fontweight='bold')
axes[1,1].tick_params(axis='x', rotation=45, labelsize=12)
axes[1,1].tick_params(axis='y', labelsize=12)
for bar, score in zip(bars4, performance_score):
    axes[1,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                  f'{score:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig(f'{tiff_dir}/model_performance_comparison.tiff', dpi=300, bbox_inches='tight', format='tiff')
plt.savefig(f'{tiff_dir}/model_performance_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 4: Feature Analysis
fig, axes = plt.subplots(1, 2, figsize=(20, 8))

# Correlation Heatmap
correlation_matrix = df[features + ['Nu']].corr()
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
            square=True, ax=axes[0], cbar_kws={'shrink': 0.8}, annot_kws={'size': 12})
axes[0].set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
axes[0].tick_params(axis='both', which='major', labelsize=12)

# Feature Importance
rf_model = models['Random Forest']
rf_model.fit(X_train, y_train)
feature_importance = pd.DataFrame({
    'feature': features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=True)

axes[1].barh(feature_importance['feature'], feature_importance['importance'], 
             color='steelblue', alpha=0.8, edgecolor='black')
axes[1].set_xlabel('Feature Importance', fontsize=14, fontweight='bold')
axes[1].set_title('Random Forest Feature Importance', fontsize=16, fontweight='bold')
axes[1].grid(True, alpha=0.3, axis='x')
axes[1].tick_params(axis='both', which='major', labelsize=12)

# Add importance values on bars
for i, v in enumerate(feature_importance['importance']):
    axes[1].text(v + 0.01, i, f'{v:.3f}', color='black', fontweight='bold', va='center')

plt.tight_layout()
plt.savefig(f'{tiff_dir}/feature_analysis.tiff', dpi=300, bbox_inches='tight', format='tiff')
plt.savefig(f'{tiff_dir}/feature_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 5: Configuration-wise Performance for All Models
fig, axes = plt.subplots(2, 3, figsize=(24, 16))
axes = axes.ravel()

for i, config in enumerate(configurations):
    ax = axes[i]
    config_data = test_data[test_data['Configuration'] == config]
    actual = config_data['Actual_Nu']
    
    # Calculate metrics for each model for this configuration
    model_performance = []
    for model_name in models.keys():
        predicted = config_data[f'{model_name}_Predicted']
        r2 = r2_score(actual, predicted)
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        model_performance.append({'Model': model_name, 'R2': r2, 'MAPE': mape})
    
    perf_df = pd.DataFrame(model_performance)
    
    # Create grouped bar plot
    x_pos = np.arange(len(models))
    width = 0.35
    
    bars1 = ax.bar(x_pos - width/2, perf_df['R2'], width, label='R²', color='skyblue', alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x_pos + width/2, perf_df['MAPE'], width, label='MAPE (%)', color='lightcoral', alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Models', fontsize=14, fontweight='bold')
    ax.set_ylabel('Scores', fontsize=14, fontweight='bold')
    ax.set_title(f'Model Performance - {config}', fontsize=15, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([m[:15] + '...' if len(m) > 15 else m for m in models.keys()], rotation=45, ha='right')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, value in zip(bars1, perf_df['R2']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    for bar, value in zip(bars2, perf_df['MAPE']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')

# Remove empty subplots if any
for i in range(len(configurations), 6):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.savefig(f'{tiff_dir}/configuration_model_performance.tiff', dpi=300, bbox_inches='tight', format='tiff')
plt.savefig(f'{tiff_dir}/configuration_model_performance.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 5: Best Model Performance for All Configurations (with consistent styling)
fig, axes = plt.subplots(2, 3, figsize=(24, 16))
axes = axes.ravel()

for i, config in enumerate(configurations):
    ax = axes[i]
    config_data = test_data[test_data['Configuration'] == config]
    
    # Get the style for this configuration
    style = config_styles[config]
    
    # Scatter plot with consistent styling
    scatter = ax.scatter(config_data['Actual_Nu'], config_data['Best_Model_Predicted'], 
                       c=[style['color']], marker=style['marker'], 
                       alpha=0.8, s=100, edgecolors='black', linewidth=1, label=config)
    
    # Perfect prediction line
    min_val = min(config_data['Actual_Nu'].min(), config_data['Best_Model_Predicted'].min())
    max_val = max(config_data['Actual_Nu'].max(), config_data['Best_Model_Predicted'].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=3, alpha=0.8, label='Perfect Prediction')
    
    # Calculate metrics for this configuration
    r2_config = r2_score(config_data['Actual_Nu'], config_data['Best_Model_Predicted'])
    mape_config = np.mean(np.abs((config_data['Actual_Nu'] - config_data['Best_Model_Predicted']) / config_data['Actual_Nu'])) * 100
    
    # Display metrics
    ax.text(0.05, 0.95, f'R² = {r2_config:.4f}\nMAPE = {mape_config:.2f}%', 
            transform=ax.transAxes, fontsize=14, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    ax.set_xlabel('Actual Nu', fontsize=14, fontweight='bold')
    ax.set_ylabel('Predicted Nu', fontsize=14, fontweight='bold')
    ax.set_title(f'{config}\nBest Model: {best_model_name}', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12, loc='lower right')
    
    # Add configuration details in the plot
    config_info = f"PPI: {config_data['PPI'].iloc[0]}, Thickness: {config_data['Thickness_mm'].iloc[0]}mm"
    ax.text(0.05, 0.85, config_info, transform=ax.transAxes, fontsize=12,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

# Remove empty subplots if any
for i in range(len(configurations), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.savefig(f'{tiff_dir}/best_model_all_configurations.tiff', dpi=300, bbox_inches='tight', format='tiff')
plt.savefig(f'{tiff_dir}/best_model_all_configurations.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 6: Comparative Performance of All Models Across Configurations
fig, axes = plt.subplots(2, 3, figsize=(24, 16))
axes = axes.ravel()

# Calculate performance metrics for each model in each configuration
config_model_performance = {}

for i, config in enumerate(configurations):
    ax = axes[i]
    config_data = test_data[test_data['Configuration'] == config]
    actual = config_data['Actual_Nu']
    
    # Prepare data for bar plot
    model_names = []
    r2_scores = []
    mape_scores = []
    
    for model_name in models.keys():
        predicted = config_data[f'{model_name}_Predicted']
        r2 = r2_score(actual, predicted)
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        
        model_names.append(model_name)
        r2_scores.append(r2)
        mape_scores.append(mape)
    
    # Create grouped bar plot
    x_pos = np.arange(len(model_names))
    width = 0.35
    
    # Use consistent colors for R² and MAPE
    bars1 = ax.bar(x_pos - width/2, r2_scores, width, label='R²', 
                   color='lightblue', alpha=0.8, edgecolor='navy', linewidth=1)
    bars2 = ax.bar(x_pos + width/2, mape_scores, width, label='MAPE (%)', 
                   color='lightcoral', alpha=0.8, edgecolor='darkred', linewidth=1)
    
    ax.set_xlabel('Models', fontsize=12, fontweight='bold')
    ax.set_ylabel('Scores', fontsize=12, fontweight='bold')
    ax.set_title(f'All Models Performance - {config}', fontsize=14, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([m[:12] + '...' if len(m) > 12 else m for m in model_names], 
                      rotation=45, ha='right', fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, value in zip(bars1, r2_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    for bar, value in zip(bars2, mape_scores):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.1, 
                f'{value:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    # Highlight the best model for this configuration
    best_model_idx = np.argmax(r2_scores)
    bars1[best_model_idx].set_edgecolor('gold')
    bars1[best_model_idx].set_linewidth(3)
    bars2[best_model_idx].set_edgecolor('gold')
    bars2[best_model_idx].set_linewidth(3)

# Remove empty subplots if any
for i in range(len(configurations), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.savefig(f'{tiff_dir}/all_models_configuration_performance.tiff', dpi=300, bbox_inches='tight', format='tiff')
plt.savefig(f'{tiff_dir}/all_models_configuration_performance.png', dpi=300, bbox_inches='tight')
plt.show()

# Visualization 7: Best Model Performance Heatmap Across Configurations
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

# Prepare data for heatmaps
config_names = []
model_names = list(models.keys())
r2_matrix = []
mape_matrix = []

for config in configurations:
    config_data = test_data[test_data['Configuration'] == config]
    actual = config_data['Actual_Nu']
    config_names.append(config)
    
    r2_row = []
    mape_row = []
    
    for model_name in model_names:
        predicted = config_data[f'{model_name}_Predicted']
        r2 = r2_score(actual, predicted)
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        
        r2_row.append(r2)
        mape_row.append(mape)
    
    r2_matrix.append(r2_row)
    mape_matrix.append(mape_row)

# R² Heatmap
im1 = ax1.imshow(r2_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
ax1.set_xticks(np.arange(len(model_names)))
ax1.set_yticks(np.arange(len(config_names)))
ax1.set_xticklabels([m[:10] + '...' if len(m) > 10 else m for m in model_names], rotation=45, ha='right')
ax1.set_yticklabels(config_names)
ax1.set_title('R² Scores Heatmap\nAcross Configurations and Models', fontsize=16, fontweight='bold')

# Add text annotations
for i in range(len(config_names)):
    for j in range(len(model_names)):
        text = ax1.text(j, i, f'{r2_matrix[i][j]:.3f}',
                       ha="center", va="center", color="black", fontweight='bold', fontsize=10)

# MAPE Heatmap
im2 = ax2.imshow(mape_matrix, cmap='RdYlGn_r', aspect='auto')  # _r for reversed colormap (lower MAPE is better)
ax2.set_xticks(np.arange(len(model_names)))
ax2.set_yticks(np.arange(len(config_names)))
ax2.set_xticklabels([m[:10] + '...' if len(m) > 10 else m for m in model_names], rotation=45, ha='right')
ax2.set_yticklabels(config_names)
ax2.set_title('MAPE Scores Heatmap\nAcross Configurations and Models', fontsize=16, fontweight='bold')

# Add text annotations
for i in range(len(config_names)):
    for j in range(len(model_names)):
        text = ax2.text(j, i, f'{mape_matrix[i][j]:.1f}%',
                       ha="center", va="center", color="black", fontweight='bold', fontsize=10)

# Add colorbars
plt.colorbar(im1, ax=ax1, shrink=0.8, label='R² Score')
plt.colorbar(im2, ax=ax2, shrink=0.8, label='MAPE (%)')

plt.tight_layout()
plt.savefig(f'{tiff_dir}/performance_heatmaps.tiff', dpi=300, bbox_inches='tight', format='tiff')
plt.savefig(f'{tiff_dir}/performance_heatmaps.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# SAVE RESULTS AND MODELS
# =============================================================================

print("\n" + "="*80)
print("SAVING RESULTS AND MODELS")
print("="*80)

# Save performance results
results_df = pd.DataFrame(results).T.round(4)
results_df.to_csv('model_performance_metrics.csv')

# Save configuration-wise results
config_results = {}
for config in configurations:
    config_data = test_data[test_data['Configuration'] == config]
    actual = config_data['Actual_Nu']
    predicted = config_data['Best_Model_Predicted']
    
    config_results[config] = {
        'R2': r2_score(actual, predicted),
        'MAPE': np.mean(np.abs((actual - predicted) / actual)) * 100,
        'MAE': mean_absolute_error(actual, predicted),
        'RMSE': np.sqrt(mean_squared_error(actual, predicted))
    }

config_results_df = pd.DataFrame(config_results).T.round(4)
config_results_df.to_csv('configuration_performance_metrics.csv')

# Save predictions and feature importance
test_data.to_csv('model_predictions.csv', index=False)
feature_importance.to_csv('feature_importance.csv', index=False)

# =============================================================================
# SAVE TRAINED MODELS FOR FUTURE USE
# =============================================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

print("\n1. Saving trained models...")
try:
    with open(f'trained_models_{timestamp}.pkl', 'wb') as f:
        pickle.dump(models, f)
    with open('trained_models.pkl', 'wb') as f:
        pickle.dump(models, f)
    print("✓ All models saved successfully")
except Exception as e:
    print(f"❌ Error saving models: {e}")

print("\n2. Saving feature scaler...")
try:
    joblib.dump(scaler, f'scaler_{timestamp}.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    print("✓ Scaler saved successfully")
except Exception as e:
    print(f"❌ Error saving scaler: {e}")

print("\n3. Saving feature names...")
try:
    with open(f'feature_names_{timestamp}.pkl', 'wb') as f:
        pickle.dump(features, f)
    with open('feature_names.pkl', 'wb') as f:
        pickle.dump(features, f)
    print("✓ Feature names saved successfully")
except Exception as e:
    print(f"❌ Error saving feature names: {e}")

print("\n4. Saving configuration information...")
try:
    configurations_info = {
        'PPI10_40mm': {'PPI': 10, 'Thickness_mm': 40, 'c': 1.37, 'n': 0.4},
        'PPI10_20mm': {'PPI': 10, 'Thickness_mm': 20, 'c': 1.05, 'n': 0.43},
        'PPI20_40mm': {'PPI': 20, 'Thickness_mm': 40, 'c': 1.66, 'n': 0.35},
        'PPI20_20mm': {'PPI': 20, 'Thickness_mm': 20, 'c': 0.95, 'n': 0.44},
        'PPI40_40mm': {'PPI': 40, 'Thickness_mm': 40, 'c': 2.11, 'n': 0.3},
        'PPI40_20mm': {'PPI': 40, 'Thickness_mm': 20, 'c': 1.04, 'n': 0.41}
    }
    
    with open(f'configurations_info_{timestamp}.pkl', 'wb') as f:
        pickle.dump(configurations_info, f)
    with open('configurations_info.pkl', 'wb') as f:
        pickle.dump(configurations_info, f)
    print("✓ Configuration information saved successfully")
except Exception as e:
    print(f"❌ Error saving configuration information: {e}")

print("\n5. Creating usage example script...")
try:
    usage_script = f'''"""
IJF ML Models - Usage Example
Generated on: {timestamp}

This script demonstrates how to use the saved models for forecasting.
"""

import pandas as pd
import numpy as np
import pickle
import joblib

def forecast_nusselt(ppi, thickness_mm, re_value, model_name='Random Forest'):
    """
    Forecast Nusselt number for given parameters.
    
    Parameters:
    - ppi: Pores per inch (10, 20, 40)
    - thickness_mm: Thickness in mm (20, 40)
    - re_value: Reynolds number
    - model_name: Name of the ML model to use
    
    Returns:
    - Predicted Nusselt number
    """
    
    # Load saved artifacts
    with open('trained_models.pkl', 'rb') as f:
        models = pickle.load(f)
    scaler = joblib.load('scaler.pkl')
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    
    # Create feature vector
    features = {{
        'PPI': ppi,
        'Thickness_mm': thickness_mm,
        'Re': re_value,
        'Re_log': np.log(re_value),
        'PPI_Thickness_Interaction': ppi * thickness_mm,
        'Surface_Density': ppi / thickness_mm
    }}
    
    # Convert to DataFrame
    X = pd.DataFrame([features])[feature_names]
    
    # Get model
    model = models[model_name]
    
    # Scale features if required
    if model_name in ['Support Vector Regression', 'Neural Network']:
        X_scaled = scaler.transform(X)
        prediction = model.predict(X_scaled)[0]
    else:
        prediction = model.predict(X)[0]
    
    return prediction

# Example usage
if __name__ == "__main__":
    print("IJF ML Models - Forecasting Example")
    print("=" * 40)
    
    # Example 1: Single prediction
    print("\\\\nExample 1: Single prediction")
    nu_pred = forecast_nusselt(ppi=20, thickness_mm=40, re_value=10000, model_name='Random Forest')
    print(f"PPI 20, 40mm, Re=10000 -> Nu = {{nu_pred:.2f}}")
    
    # Example 2: Compare all models
    print("\\\\nExample 2: Compare all models")
    with open('trained_models.pkl', 'rb') as f:
        models = pickle.load(f)
        
    for model_name in models.keys():
        nu_pred = forecast_nusselt(ppi=20, thickness_mm=40, re_value=10000, model_name=model_name)
        print(f"{{model_name:25s}}: Nu = {{nu_pred:.2f}}")
    
    # Example 3: Forecast for multiple Reynolds numbers
    print("\\\\nExample 3: Forecast for multiple Re values")
    re_values = [5000, 10000, 15000, 20000]
    for re in re_values:
        nu_pred = forecast_nusselt(ppi=10, thickness_mm=20, re_value=re, model_name='Gradient Boosting')
        print(f"PPI 10, 20mm, Re={{re:5d}} -> Nu = {{nu_pred:.2f}}")

    print("\\\\nSUCCESS: Usage examples completed successfully!")
'''

    with open('example_usage.py', 'w', encoding='utf-8') as f:
        f.write(usage_script)
    print("✓ Usage example script created: 'example_usage.py'")
except Exception as e:
    print(f"❌ Error creating usage script: {e}")

# =============================================================================
# FINAL SUMMARY
# =============================================================================

print("\n" + "="*80)
print("TRAINING COMPLETE - SUMMARY")
print("="*80)

print(f"\n🏆 BEST PERFORMING MODEL: {best_model_name}")
print(f"   R² Score: {results[best_model_name]['R2']:.4f}")
print(f"   MAPE: {results[best_model_name]['MAPE']:.2f}%")

print("\n📊 MODEL RANKING (by R²):")
ranked_models = sorted(results.items(), key=lambda x: x[1]['R2'], reverse=True)
for i, (name, metrics) in enumerate(ranked_models, 1):
    print(f"   {i}. {name}: R² = {metrics['R2']:.4f}, MAPE = {metrics['MAPE']:.2f}%")

print("\n🔧 MODELS TRAINED AND SAVED:")
for model_name in models.keys():
    print(f"   ✓ {model_name}")

print(f"\n📁 TIFF IMAGES SAVED IN: {tiff_dir}/")
print("   Generated TIFF files:")
tiff_files = [f for f in os.listdir(tiff_dir) if f.endswith('.tiff')]
for file in tiff_files:
    print(f"     - {file}")

print("\n💾 ADDITIONAL FILES GENERATED:")
print("   Analysis Files:")
print("     - model_performance_metrics.csv")
print("     - configuration_performance_metrics.csv")
print("     - model_predictions.csv")
print("     - feature_importance.csv")
print("   Model Files:")
print("     - trained_models.pkl (all 6 ML models)")
print("     - scaler.pkl (feature scaler)")
print("     - feature_names.pkl")
print("     - configurations_info.pkl")
print("     - example_usage.py (ready-to-run forecasting examples)")

print("\n🎯 NEXT STEPS:")
print("   1. Run: python example_usage.py")
print("   2. Use the forecast_nusselt() function in your projects")
print("   3. All models are ready for forecasting!")

print(f"\n✅ Training completed successfully at: {timestamp}")