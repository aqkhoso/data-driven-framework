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

# =============================================================================
# VISUALIZATION 1: Best Model Performance for All Configurations
# =============================================================================

fig, axes = plt.subplots(2, 3, figsize=(20, 14))
axes = axes.ravel()

for i, config in enumerate(configurations):
    ax = axes[i]
    config_data = test_data[test_data['Configuration'] == config]
    
    # Get the style for this configuration
    style = config_styles[config]
    
    # Scatter plot with consistent styling
    scatter = ax.scatter(config_data['Actual_Nu'], config_data['Best_Model_Predicted'], 
                       c=[style['color']], marker=style['marker'], 
                       alpha=0.8, s=80, edgecolors='black', linewidth=0.8)
    
    # Perfect prediction line
    min_val = min(config_data['Actual_Nu'].min(), config_data['Best_Model_Predicted'].min())
    max_val = max(config_data['Actual_Nu'].max(), config_data['Best_Model_Predicted'].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.8, label='Perfect Prediction')
    
    # Calculate metrics for this configuration
    r2_config = r2_score(config_data['Actual_Nu'], config_data['Best_Model_Predicted'])
    mape_config = np.mean(np.abs((config_data['Actual_Nu'] - config_data['Best_Model_Predicted']) / config_data['Actual_Nu'])) * 100
    
    # Display configuration title and details in the pattern from your example
    ax.text(0.05, 0.95, f'{config}\nBest Model: {best_model_name}', 
            transform=ax.transAxes, fontsize=14, fontweight='bold', verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # Display metrics in the format from your example
    ax.text(0.05, 0.75, f'R² = {r2_config:.4f}\nMAPE = {mape_config:.2f}%', 
            transform=ax.transAxes, fontsize=12, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    # Add configuration details
    ppi = config_data['PPI'].iloc[0]
    thickness = config_data['Thickness_mm'].iloc[0]
    ax.text(0.05, 0.60, f'(PPI: {ppi}, Thickness: {thickness}mm)', 
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    ax.set_xlabel('Actual Nu', fontsize=12, fontweight='bold')
    ax.set_ylabel('Predicted Nu', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc='lower right')

# Remove empty subplots if any
for i in range(len(configurations), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.savefig(f'{tiff_dir}/best_model_all_configurations.tiff', dpi=300, bbox_inches='tight', format='tiff')
plt.savefig(f'{tiff_dir}/best_model_all_configurations.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# VISUALIZATION 2: All Models Comparison for Each Configuration
# =============================================================================

# Create a comprehensive comparison for each configuration
for config in configurations:
    fig, axes = plt.subplots(2, 3, figsize=(20, 14))
    axes = axes.ravel()
    
    config_data = test_data[test_data['Configuration'] == config]
    style = config_styles[config]
    
    for i, (model_name, ax) in enumerate(zip(models.keys(), axes)):
        # Scatter plot for this model
        scatter = ax.scatter(config_data['Actual_Nu'], config_data[f'{model_name}_Predicted'], 
                           c=[style['color']], marker=style['marker'], 
                           alpha=0.8, s=80, edgecolors='black', linewidth=0.8)
        
        # Perfect prediction line
        min_val = min(config_data['Actual_Nu'].min(), config_data[f'{model_name}_Predicted'].min())
        max_val = max(config_data['Actual_Nu'].max(), config_data[f'{model_name}_Predicted'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.8, label='Perfect Prediction')
        
        # Calculate metrics
        actual = config_data['Actual_Nu']
        predicted = config_data[f'{model_name}_Predicted']
        r2 = r2_score(actual, predicted)
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        
        # Display model name and metrics
        ax.text(0.05, 0.95, f'{config}\n{model_name}', 
                transform=ax.transAxes, fontsize=12, fontweight='bold', verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        ax.text(0.05, 0.75, f'R² = {r2:.4f}\nMAPE = {mape:.2f}%', 
                transform=ax.transAxes, fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        
        # Add configuration details
        ppi = config_data['PPI'].iloc[0]
        thickness = config_data['Thickness_mm'].iloc[0]
        ax.text(0.05, 0.60, f'(PPI: {ppi}, Thickness: {thickness}mm)', 
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        ax.set_xlabel('Actual Nu', fontsize=11, fontweight='bold')
        ax.set_ylabel('Predicted Nu', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc='lower right')
    
    plt.tight_layout()
    plt.savefig(f'{tiff_dir}/all_models_{config}_comparison.tiff', dpi=300, bbox_inches='tight', format='tiff')
    plt.savefig(f'{tiff_dir}/all_models_{config}_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

# =============================================================================
# VISUALIZATION 3: Consolidated Model Performance Comparison
# =============================================================================

fig, axes = plt.subplots(2, 3, figsize=(20, 14))
axes = axes.ravel()

models_list = list(models.keys())
r2_scores = [results[model]['R2'] for model in models_list]
mape_scores = [results[model]['MAPE'] for model in models_list]
rmse_scores = [results[model]['RMSE'] for model in models_list]

# R² Scores
bars1 = axes[0].bar(models_list, r2_scores, color='skyblue', alpha=0.8, edgecolor='black')
axes[0].set_title('Model Performance: R² Scores', fontsize=14, fontweight='bold')
axes[0].set_ylabel('R² Score', fontsize=12, fontweight='bold')
axes[0].tick_params(axis='x', rotation=45)
for bar, score in zip(bars1, r2_scores):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{score:.4f}', ha='center', va='bottom', fontweight='bold')

# MAPE Scores
bars2 = axes[1].bar(models_list, mape_scores, color='lightcoral', alpha=0.8, edgecolor='black')
axes[1].set_title('Model Performance: MAPE (%)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Mean Absolute Percentage Error (%)', fontsize=12, fontweight='bold')
axes[1].tick_params(axis='x', rotation=45)
for bar, score in zip(bars2, mape_scores):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                f'{score:.2f}%', ha='center', va='bottom', fontweight='bold')

# RMSE Scores
bars3 = axes[2].bar(models_list, rmse_scores, color='lightgreen', alpha=0.8, edgecolor='black')
axes[2].set_title('Model Performance: RMSE', fontsize=14, fontweight='bold')
axes[2].set_ylabel('Root Mean Square Error', fontsize=12, fontweight='bold')
axes[2].tick_params(axis='x', rotation=45)
for bar, score in zip(bars3, rmse_scores):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{score:.4f}', ha='center', va='bottom', fontweight='bold')

# Overall Performance Score
performance_score = [(1 - mape/100) * r2 for mape, r2 in zip(mape_scores, r2_scores)]
bars4 = axes[3].bar(models_list, performance_score, color='gold', alpha=0.8, edgecolor='black')
axes[3].set_title('Overall Performance Score\n(R² × (1 - MAPE/100))', fontsize=14, fontweight='bold')
axes[3].set_ylabel('Performance Score', fontsize=12, fontweight='bold')
axes[3].tick_params(axis='x', rotation=45)
for bar, score in zip(bars4, performance_score):
    axes[3].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{score:.4f}', ha='center', va='bottom', fontweight='bold')

# Configuration-wise Best Performance
config_best_r2 = []
for config in configurations:
    config_data = test_data[test_data['Configuration'] == config]
    actual = config_data['Actual_Nu']
    best_r2 = 0
    for model_name in models.keys():
        predicted = config_data[f'{model_name}_Predicted']
        r2 = r2_score(actual, predicted)
        if r2 > best_r2:
            best_r2 = r2
    config_best_r2.append(best_r2)

bars5 = axes[4].bar(configurations, config_best_r2, color='orchid', alpha=0.8, edgecolor='black')
axes[4].set_title('Best R² Score per Configuration', fontsize=14, fontweight='bold')
axes[4].set_ylabel('Best R² Score', fontsize=12, fontweight='bold')
axes[4].tick_params(axis='x', rotation=45)
for bar, score in zip(bars5, config_best_r2):
    axes[4].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{score:.4f}', ha='center', va='bottom', fontweight='bold')

# Feature Importance
rf_model = models['Random Forest']
rf_model.fit(X_train, y_train)
feature_importance = pd.DataFrame({
    'feature': features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=True)

axes[5].barh(feature_importance['feature'], feature_importance['importance'], 
             color='steelblue', alpha=0.8, edgecolor='black')
axes[5].set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
axes[5].set_title('Random Forest Feature Importance', fontsize=14, fontweight='bold')
axes[5].grid(True, alpha=0.3, axis='x')

# Add importance values on bars
for i, v in enumerate(feature_importance['importance']):
    axes[5].text(v + 0.01, i, f'{v:.3f}', color='black', fontweight='bold', va='center')

plt.tight_layout()
plt.savefig(f'{tiff_dir}/consolidated_performance_metrics.tiff', dpi=300, bbox_inches='tight', format='tiff')
plt.savefig(f'{tiff_dir}/consolidated_performance_metrics.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# VISUALIZATION 4: Configuration-wise Model Performance Matrix
# =============================================================================

fig, axes = plt.subplots(2, 3, figsize=(20, 14))
axes = axes.ravel()

for i, config in enumerate(configurations):
    ax = axes[i]
    config_data = test_data[test_data['Configuration'] == config]
    actual = config_data['Actual_Nu']
    
    # Calculate performance metrics for each model
    model_names = []
    r2_scores_config = []
    mape_scores_config = []
    
    for model_name in models.keys():
        predicted = config_data[f'{model_name}_Predicted']
        r2 = r2_score(actual, predicted)
        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        
        model_names.append(model_name)
        r2_scores_config.append(r2)
        mape_scores_config.append(mape)
    
    # Create grouped bar plot
    x_pos = np.arange(len(model_names))
    width = 0.35
    
    bars1 = ax.bar(x_pos - width/2, r2_scores_config, width, label='R²', 
                   color='lightblue', alpha=0.8, edgecolor='navy', linewidth=1)
    bars2 = ax.bar(x_pos + width/2, mape_scores_config, width, label='MAPE (%)', 
                   color='lightcoral', alpha=0.8, edgecolor='darkred', linewidth=1)
    
    ax.set_xlabel('Models', fontsize=11, fontweight='bold')
    ax.set_ylabel('Scores', fontsize=11, fontweight='bold')
    ax.set_title(f'All Models Performance - {config}', fontsize=13, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([m[:10] + '...' if len(m) > 10 else m for m in model_names], 
                      rotation=45, ha='right', fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, value in zip(bars1, r2_scores_config):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.01, 
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=8)
    
    for bar, value in zip(bars2, mape_scores_config):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height + 0.1, 
                f'{value:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=8)
    
    # Highlight the best model for this configuration
    best_model_idx = np.argmax(r2_scores_config)
    bars1[best_model_idx].set_edgecolor('gold')
    bars1[best_model_idx].set_linewidth(3)
    bars2[best_model_idx].set_edgecolor('gold')
    bars2[best_model_idx].set_linewidth(3)

plt.tight_layout()
plt.savefig(f'{tiff_dir}/configuration_wise_model_performance.tiff', dpi=300, bbox_inches='tight', format='tiff')
plt.savefig(f'{tiff_dir}/configuration_wise_model_performance.png', dpi=300, bbox_inches='tight')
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

print(f"\n📁 TIFF IMAGES SAVED IN: {tiff_dir}/")
print("   Generated TIFF files:")
tiff_files = [f for f in os.listdir(tiff_dir) if f.endswith('.tiff')]
for file in sorted(tiff_files):
    print(f"     - {file}")

print("\n🎯 NEXT STEPS:")
print("   1. Run: python example_usage.py")
print("   2. Use the forecast_nusselt() function in your projects")
print("   3. All models are ready for forecasting!")

print(f"\n✅ Training completed successfully at: {timestamp}")