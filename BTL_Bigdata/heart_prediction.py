import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import classification_report, mean_squared_error, accuracy_score, confusion_matrix, f1_score, recall_score
from mlxtend.frequent_patterns import apriori, association_rules
import warnings

# Cấu hình hệ thống
warnings.filterwarnings('ignore')
sns.set(style="whitegrid")
plt.rcParams['font.sans-serif'] = ['Arial'] # Đảm bảo hiển thị tốt

def load_and_preprocess():
    print("--- 1. Tiền xử lý & Chuẩn hóa dữ liệu chuyên sâu ---")
    try:
        df = pd.read_csv('heart_disease_uci.csv')
    except:
        df = pd.read_csv('heart_disease_uci.csv.csv')

    # Loại bỏ cột không cần thiết
    df = df.drop(columns=['id', 'dataset'], errors='ignore')

    # Xử lý giá trị thiếu thông minh: Median cho số, Mode cho chữ
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns
    
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    for col in categorical_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Tạo biến mục tiêu (0: Không bệnh, 1: Có bệnh)
    df['target'] = (df['num'] > 0).astype(int)
    
    # Mã hóa dữ liệu phân loại
    le = LabelEncoder()
    df_encoded = df.copy()
    for col in categorical_cols:
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))

    # Chuẩn hóa (Scaling)
    scaler = StandardScaler()
    cols_to_scale = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak']
    df_encoded[cols_to_scale] = scaler.fit_transform(df_encoded[cols_to_scale])
    
    return df, df_encoded

def perform_eda(df):
    print("\n--- 2. Phân tích khám phá dữ liệu (EDA) ---")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Biểu đồ 1: Ma trận tương quan với Target
    corr = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(corr[['target']].sort_values(by='target', ascending=False), 
                annot=True, cmap='RdYlGn', ax=axes[0])
    axes[0].set_title('Mức độ ảnh hưởng của các chỉ số tới Bệnh tim')

    # Biểu đồ 2: Phân phối độ tuổi theo tình trạng bệnh
    sns.histplot(data=df, x='age', hue='target', kde=True, ax=axes[1])
    axes[1].set_title('Phân phối độ tuổi và Tình trạng bệnh')
    plt.show()

def association_and_clustering(df_encoded):
    print("\n--- 3. Khai phá luật kết hợp & Phân cụm ---")
    # Association Rules
    df_bin = (df_encoded[['cp', 'sex', 'exang', 'target']] > 0.5).astype(bool)
    frequent = apriori(df_bin, min_support=0.1, use_colnames=True)
    rules = association_rules(frequent, metric="lift", min_threshold=1.1)
    print("- Top 3 luật kết hợp quan trọng nhất:")
    print(rules[['antecedents', 'consequents', 'lift']].head(3))

    # Clustering
    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    df_encoded['cluster'] = kmeans.fit_predict(df_encoded.drop(columns=['num', 'target']))
    print(f"- Phân bổ cụm bệnh nhân: {df_encoded['cluster'].value_counts().to_dict()}")
    return df_encoded

def train_and_optimize(df_encoded):
    print("\n--- 4. Huấn luyện & Tối ưu hóa mô hình ---")
    X = df_encoded.drop(columns=['num', 'target', 'cluster'])
    y = df_encoded['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Tối ưu hóa Random Forest bằng GridSearchCV
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [None, 10, 20],
        'class_weight': ['balanced']
    }
    grid_search = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5, scoring='f1')
    grid_search.fit(X_train, y_train)
    best_rf = grid_search.best_estimator_

    # So sánh với các mô hình khác
    models = {
        "Random Forest (Optimized)": best_rf,
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results.append({
            "Mô hình": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Recall (Y khoa)": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred)
        })

    print(pd.DataFrame(results))
    return best_rf, X_test, y_test, X

def visualize_final(best_model, X_test, y_test, X, df):
    print("\n--- 5. Trực quan hóa báo cáo cuối cùng ---")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0])
    axes[0,0].set_title('Ma trận nhầm lẫn (Độ chính xác dự báo)')

    # 2. Feature Importance
    importance = pd.Series(best_model.feature_importances_, index=X.columns)
    importance.nlargest(10).plot(kind='barh', ax=axes[0,1], color='teal')
    axes[0,1].set_title('Top 10 yếu tố quyết định bệnh lý')

    # 3. Phân tích OLAP: Tỉ lệ bệnh theo giới tính và nhóm tuổi
    df['age_group'] = pd.cut(df['age'], bins=[0, 45, 60, 100], labels=['Trẻ', 'Trung niên', 'Già'])
    olap = df.pivot_table(values='target', index='age_group', columns='sex', aggfunc='mean')
    sns.heatmap(olap, annot=True, cmap='YlOrRd', ax=axes[1,0])
    axes[1,0].set_title('Tỉ lệ bệnh theo Nhóm tuổi & Giới tính')

    # 4. Boxplot: Huyết áp và Tình trạng bệnh
    sns.boxplot(data=df, x='target', y='trestbps', ax=axes[1,1])
    axes[1,1].set_title('Phân bố Huyết áp theo Tình trạng bệnh')

    plt.tight_layout()
    plt.savefig('Heart_Disease_Professional_Report.png')
    plt.show()

# Thực thi chương trình
if __name__ == "__main__":
    df_raw, df_enc = load_and_preprocess()
    perform_eda(df_raw)
    df_enc = association_and_clustering(df_enc)
    best_model, X_test, y_test, X_features = train_and_optimize(df_enc)
    visualize_final(best_model, X_test, y_test, X_features, df_raw)
    print("\n[HOÀN THÀNH] Báo cáo đã được trích xuất thành công.")