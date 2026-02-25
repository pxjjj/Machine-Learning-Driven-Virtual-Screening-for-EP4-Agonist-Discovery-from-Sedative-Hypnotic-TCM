import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import re
import hashlib
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.utils import resample
from sklearn.metrics import roc_curve, auc, confusion_matrix, accuracy_score, classification_report, matthews_corrcoef
from sklearn.model_selection import GridSearchCV

def preprocess_data(df):
    # 创建基础DataFrame副本
    df_processed = df.copy()

    # 处理数值列
    numeric_columns = ['HIdistance', 'HILIGCARBONIDX', 'HIPROTCARBONIDX',
                       'DIST_H-A', 'DIST_D-A', 'HBDONORIDX', 'HBACCEPTORIDX',
                       'PSdistance', 'ANGLE', 'SBdistance', 'HAdistance', 'DON_IDX', 'ACC_IDX']
    df_processed[numeric_columns] = df_processed[numeric_columns].fillna(0)

    # 处理字符串列
    string_columns = ['HI', 'HB', 'PS', 'SB', 'HA']
    for col in string_columns:
        df_processed[col] = df_processed[col].astype(str).replace('nan', '')

    # 创建一个存储所有新特征的字典
    new_features = {}

    # 计数特征
    for col in string_columns:
        new_features[f'{col}_count'] = df_processed[col].str.len().gt(0).astype(int)

    def safe_str_contains(series, pattern):
        return series.str.contains(pattern, na=False).astype(int)

    # 定义权重特征
    positive_weight_residues = ['106_GLY', '62_ALA', '316_ARG', '80_TYR', '76_THR',
                                '168_THR', '169_TRP', '163_LEU', '167_ASP']
    negative_weight_residues = ['106_ARG', '62_LEU', '316_ALA', '80_ALA', '76_ALA',
                                '168_ALA', '169_ALA', '163_ARG', '167_GLY']

    # 添加权重特征
    for col in string_columns:
        col_lower = col.lower()
        # 高权重特征 (±2)
        for i, residue in enumerate(positive_weight_residues):
            new_features[f'{col_lower}_pos_weight_{i + 1}'] = safe_str_contains(df_processed[col], residue) * 2
        for i, residue in enumerate(negative_weight_residues):
            new_features[f'{col_lower}_neg_weight_{i + 1}'] = safe_str_contains(df_processed[col], residue) * -2

    def unique_amino_hash(row_content, predefined_list):
        if pd.isna(row_content) or row_content == '':
            return 0
        amino_acids = row_content.split()
        hash_sum = 0
        for amino in amino_acids:
            if amino not in predefined_list:
                hash_object = hashlib.md5(amino.encode())
                hash_sum += int(hash_object.hexdigest()[:8], 16) % (2 ** 31)
        return hash_sum

    # 预定义的氨基酸列表
    predefined = {
        'hi': ['288_LEU', '2_PHE', '323_ILE', '313_GLN', '1_ALA'],
        'hb': ['68_GLY', '315_ILE', '98_ILE', '169_TRP', '102_PHE', '83_GLY', '72_VAL'],
        'ha': ['95_SER', '170_CYS', '69_THR', '315_ILE', '98_ILE', '83_GLY', '99_LEU',
               '319_SER', '68_GLY', '79_THR', '80_TYR', '316_ARG', '75_VAL', '168_THR', '20_PRO'],
        'ps': ['169_TRP'],
        'sb': []
    }

    # HI特征
    hi_features = {
        'hi_1': safe_str_contains(df_processed['HI'], '288_LEU'),
        'hi_2': safe_str_contains(df_processed['HI'], '2_PHE'),
        'hi_3': safe_str_contains(df_processed['HI'], '323_ILE'),
        'hi_4': safe_str_contains(df_processed['HI'], '313_GLN') * -1,
        'hi_5': safe_str_contains(df_processed['HI'], '1_ALA') * -1,
        'hi_unique': df_processed['HI'].apply(lambda x: unique_amino_hash(x, predefined['hi']))
    }
    new_features.update(hi_features)

    # HB特征
    hb_residues = predefined['hb']
    hb_features = {
        f'hb_{i + 1}': safe_str_contains(df_processed['HB'], residue)
        for i, residue in enumerate(hb_residues)
    }
    hb_features['hb_unique'] = df_processed['HB'].apply(lambda x: unique_amino_hash(x, predefined['hb']))
    new_features.update(hb_features)

    # HA特征
    ha_residues = predefined['ha']
    ha_features = {
        f'ha_{i + 1}': safe_str_contains(df_processed['HA'], residue)
        for i, residue in enumerate(ha_residues, 1)
    }
    ha_features['ha_unique'] = df_processed['HA'].apply(lambda x: unique_amino_hash(x, predefined['ha']))
    new_features.update(ha_features)

    # PS和SB特征
    new_features.update({
        'ps_1': safe_str_contains(df_processed['PS'], '169_TRP'),
        'ps_unique': df_processed['PS'].apply(lambda x: unique_amino_hash(x, predefined['ps'])),
        'sb_unique': df_processed['SB'].apply(lambda x: unique_amino_hash(x, predefined['sb']))
    })

    # 一次性合并所有特征
    feature_df = pd.DataFrame(new_features, index=df_processed.index)
    final_df = pd.concat([df_processed[numeric_columns], feature_df], axis=1)

    return final_df

def plot_feature_importance(feature_importance_df, model_name):
    # 确保传入的DataFrame有正确的列名
    feature_importance_df = feature_importance_df.rename(columns={
        'Importance': 'Importance',
        'Features': 'Features'
    }, errors='ignore')  # 使用errors='ignore'以避免列名不匹配的错误

    # 只保留前15个特征
    feature_importance_df = feature_importance_df.head(15)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Features', data=feature_importance_df)
    plt.title(f'{model_name} - Feature Importance Analysis (Top 15)')
    plt.tight_layout()
    plt.savefig(f'{model_name}_feature_importance.png')
    plt.close()

def plot_confusion_matrix(y_test, y_pred, model_name):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{model_name} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f'{model_name}_confusion_matrix.png')
    plt.close()

def plot_roc_curve(y_test, y_probs, model_name):
    """Plot ROC curve for the model"""
    fpr, tpr, _ = roc_curve(y_test, y_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{model_name} - Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.savefig(f'{model_name}_roc_curve.png')
    plt.close()

def plot_all_roc_curves(models_results):
    plt.figure(figsize=(10, 8))

    for model_name, results in models_results.items():
        fpr, tpr, _ = roc_curve(results['y_test'], results['y_probs'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic Comparison')
    plt.legend(loc="lower right")
    plt.grid(True)
    
    # 修改保存格式为.tiff，增加dpi参数
    plt.savefig('all_models_roc_comparison.tiff', format='tiff', dpi=1200, bbox_inches='tight')
    plt.close()

# Model training and evaluation function
def train_and_evaluate_models():
    try:
        negative_df = pd.read_csv('/data3/xutianrui/Pengxiaojin/exercise2/2.25.2/yiner.csv')
        positive_df = pd.read_csv('/data3/xutianrui/Pengxiaojin/exercise2/2.25.2/yangxin.csv')
    except Exception as e:
        print(f"Error reading data: {e}")
        return None, None

    negative_df['label'] = 0
    positive_df['label'] = 1

    negative_upsampled = resample(negative_df,
                                  replace=True,
                                  n_samples=len(positive_df),
                                  random_state=42)

    data = pd.concat([negative_upsampled, positive_df], axis=0)

    X = preprocess_data(data)
    y = data['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Feature standardization
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 定义模型
    models = {
        'RandomForest': {
            'model': RandomForestClassifier(random_state=42, class_weight='balanced'),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, 30]
            }
        },
        'GradientBoosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7]
            }
        },
        'SVM': {
            'model': SVC(probability=True, random_state=42, class_weight='balanced'),
            'params': {
                'C': [0.1, 1, 10, 100],
                'gamma': ['scale', 'auto', 0.1, 0.01]
            }
        },
        'LogisticRegression': {
            'model': LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000),
            'params': {
                'C': [0.01, 0.1, 1, 10, 100],
                'penalty': ['l2']
            }
        },
        'NeuralNetwork': {
            'model': MLPClassifier(max_iter=1000, random_state=42),
            'params': {
                'hidden_layer_sizes': [(50,), (100,100),(100,)],
                'alpha': [0.0001, 0.001]
            }
        }
    }

    # 存储结果
    results = {}
    best_models = {}
    best_accuracy = 0
    best_model_name = None
    best_model = None
    models_roc_data = {}

    # 训练和评估每个模型
    for name, model_info in models.items():
        print(f"\nTraining {name}...")
        print(f"Performing grid search for {name}...")
        grid_search = GridSearchCV(
            model_info['model'],
            model_info['params'],
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )

        # 执行网格搜索
        grid_search.fit(X_train_scaled, y_train)
        
        # 获取最佳模型
        current_model = grid_search.best_estimator_
        
        # 存储当前模型
        best_models[name] = current_model

        # 在测试集上评估
        y_pred = current_model.predict(X_test_scaled)
        y_probs = current_model.predict_proba(X_test_scaled)[:, 1]
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = accuracy

        print(f"\n{name} Model Evaluation Results:")
        print(classification_report(y_test, y_pred))

        # 绘制ROC曲线
        plot_roc_curve(y_test, y_probs, name)

        # 存储ROC曲线数据
        models_roc_data[name] = {
            'y_test': y_test,
            'y_probs': y_probs
        }

        # 绘制混淆矩阵
        plot_confusion_matrix(y_test, y_pred, name)

        # 检查特征重要性（对于支持的模型）
        if hasattr(current_model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'Features': X.columns,
                'Importance': current_model.feature_importances_
            }).sort_values('Importance', ascending=False)

            print(f"\n{name} Feature Importance:")
            print(feature_importance)
            plot_feature_importance(feature_importance, name)

        # 更新全局最佳模型
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_name = name
            best_model = current_model

        # Matthews相关系数
        mcc = matthews_corrcoef(y_test, y_pred)
        print(f"Matthews Correlation Coefficient (MCC): {mcc}")

    # 绘制所有模型的ROC曲线比较图
    plot_all_roc_curves(models_roc_data)

    print("\nModel Performance Comparison:")
    results_df = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': list(results.values())
    }).sort_values('Accuracy', ascending=False)
    print(results_df)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Accuracy', y='Model', data=results_df)
    plt.title('Model Performance Comparison')
    plt.tight_layout()
    plt.savefig('model_comparison.png')

    print(f"\nBest model is {best_model_name}, with accuracy {best_accuracy:.4f}")

    if best_model is not None:
        joblib.dump(best_model, f'best_model_{best_model_name}.pkl')
        joblib.dump(scaler, 'scaler.pkl')
        print(f"\nBest model saved as 'best_model_{best_model_name}.pkl'")
        print("Scaler saved as 'scaler.pkl'")

    return best_model, scaler


def load_model(model_path, scaler_path):
    """Load saved model and scaler"""
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        return model, scaler
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None


def predict_new_sample(model, scaler, new_data, save_path):
    """Predict new samples and save results to CSV"""
    if model is None or scaler is None:
        print("Error: Model or scaler not properly loaded")
        return None, None

    try:
        processed_data = preprocess_data(new_data)
        scaled_data = scaler.transform(processed_data)
        probability = model.predict_proba(scaled_data)
        prediction = model.predict(scaled_data)

        results_df = new_data.copy()
        results_df['Prediction'] = ['Positive' if pred == 1 else 'Negative' for pred in prediction]
        results_df['Negative_Probability'] = probability[:, 0]
        results_df['Positive_Probability'] = probability[:, 1]

        # 输出预测结果
        for i, (pred, prob) in enumerate(zip(prediction, probability)):
            print(f"\nSample {i + 1}:")
            print(f"Prediction: {'Positive' if pred == 1 else 'Negative'}")
            print(f"Probability: Negative {prob[0]:.4f}, Positive {prob[1]:.4f}")

        # 保存结果
        output_filename = save_path
        results_df.to_csv(output_filename, index=False)
        print(f"\nPrediction results saved to {output_filename}")

        # 输出统计信息
        print("\nPrediction Summary:")
        print(f"Total samples: {len(prediction)}")
        print(f"Positive predictions: {sum(prediction)} ({sum(prediction) / len(prediction) * 100:.1f}%)")
        print(
            f"Negative predictions: {len(prediction) - sum(prediction)} ({(1 - sum(prediction) / len(prediction)) * 100:.1f}%)")

        return prediction, probability
    except Exception as e:
        print(f"Error in prediction process: {e}")
        return None, None



if __name__ == "__main__":
    best_model, scaler = train_and_evaluate_models()

    if best_model is not None:
        print("\nModel training completed!")
    else:
        print("Model training failed, please check data and code.")