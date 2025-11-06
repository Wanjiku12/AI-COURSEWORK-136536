# diamonds_analysis_short.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score

def main():
    # 1. Load data
    print("1. Loading diamonds dataset...")
    try:
        df = pd.read_csv('diamonds.csv')
    except:
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv"
        df = pd.read_csv(url)
    
     # 2. Clean and sample
    df_clean = df.drop_duplicates()
    diamonds_model = df_clean.sample(12500, random_state=42)
    print(f"2. Cleaned data: {len(diamonds_model)} records")
    
    # 3. EDA Insights
print("\n3. EDA Insights:")
print(f"   - Carat-Price correlation: {diamonds_model['carat'].corr(diamonds_model['price']):.3f}")
print(f"   - Avg price by cut:\n{diamonds_model.groupby('cut')['price'].mean()}")
print(f"   - Color impact: {diamonds_model.groupby('color')['price'].mean().sort_values(ascending=False).index[0]} has highest avg price")
    
    # 4. Prepare features
    le = LabelEncoder()
diamonds_model['cut_enc'] = le.fit_transform(diamonds_model['cut'])
diamonds_model['color_enc'] = le.fit_transform(diamonds_model['color'])
    diamonds_model['clarity_enc'] = le.fit_transform(diamonds_model['clarity'])
    
    features = ['carat', 'depth', 'table', 'x', 'y', 'z', 'cut_enc', 'color_enc', 'clarity_enc']
    X = diamonds_model[features]
    y = diamonds_model['price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 5. Linear Regression
    print("\n4. Linear Regression Model:")
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    lr_score = r2_score(y_test, lr.predict(X_test_scaled))
    print(f"   R² Score: {lr_score:.4f}")
    
    # 6. PCA + Linear Regression
    print("\n5. PCA + Linear Regression:")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_train_scaled[:, :6])  # Use only continuous features
    X_test_pca = pca.transform(X_test_scaled[:, :6])
    
    lr_pca = LinearRegression()
    lr_pca.fit(X_pca, y_train)
    pca_score = r2_score(y_test, lr_pca.predict(X_test_pca))
    print(f"   R² Score: {pca_score:.4f}")
    print(f"   Explained variance: {sum(pca.explained_variance_ratio_):.3f}")
    
    # 7. Regularization Models
    print("\n6. Regularization Models:")
    lasso = Lasso(alpha=0.1)
    lasso.fit(X_train_scaled, y_train)
    lasso_score = r2_score(y_test, lasso.predict(X_test_scaled))
    print(f"   Lasso R²: {lasso_score:.4f}")
    
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_scaled, y_train)
    ridge_score = r2_score(y_test, ridge.predict(X_test_scaled))
    print(f"   Ridge R²: {ridge_score:.4f}")
    
    # 8. Model Comparison
    print("\n7. Model Comparison:")
    models = {
        'Linear Regression': lr_score,
        'PCA + Linear Regression': pca_score, 
        'Lasso Regression': lasso_score,
        'Ridge Regression': ridge_score
    }
    
    best_model = max(models, key=models.get)
    print(f"   Best model: {best_model} (R² = {models[best_model]:.4f})")
    
    if best_model == 'Linear Regression':
        print("   Reason: Uses all features without dimensionality reduction")
    elif best_model == 'PCA + Linear Regression':
        print("   Reason: Effective noise reduction through PCA")
    elif 'Lasso' in best_model:
        print("   Reason: Feature selection eliminates irrelevant features")
    else:
        print("   Reason: Handles multicollinearity well")

if __name__ == "__main__":
    main()