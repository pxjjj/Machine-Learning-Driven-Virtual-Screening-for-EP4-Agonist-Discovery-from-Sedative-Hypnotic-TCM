import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings('ignore')


def load_and_preprocess_data(file_path):
    # 读取CSV文件
    df = pd.read_csv(file_path)

    # 分离特征和标签
    X = df.iloc[:, :40]  # 前40列作为特征
    y = df['label']  # 标签列

    # 数据分割
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def plot_roc_curves(models, X_test, y_test, output_dir):
    """绘制所有模型的ROC曲线并保存"""
    plt.figure(figsize=(12, 10))

    for name, model in models.items():
        # 获取预测概率
        if hasattr(model, 'predict_proba'):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        else:  # 对于SVM等没有predict_proba的模型，使用decision_function
            y_pred_proba = model.decision_function(X_test)

        # 计算ROC曲线
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        # 绘制ROC曲线
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves for All Models')
    plt.legend(loc="lower right")
    plt.grid(True)

    # 保存图形
    plt.savefig(os.path.join(output_dir, 'roc_curves.png'))
    plt.close()


def plot_confusion_matrices(models, X_test, y_test, output_dir):
    """绘制所有模型的混淆矩阵并保存"""
    n_models = len(models)
    fig, axes = plt.subplots(2, (n_models + 1) // 2, figsize=(15, 10))
    axes = axes.flatten()

    for i, (name, model) in enumerate(models.items()):
        # 获取预测结果
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        # 绘制混淆矩阵
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
        axes[i].set_title(f'Confusion Matrix - {name}')
        axes[i].set_xlabel('Predicted')
        axes[i].set_ylabel('True')

    # 隐藏多余的子图
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()

    # 保存图形
    plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'))
    plt.close()


def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    # 定义模型和参数网格
    models = {
        'logistic_regression': {
            'model': LogisticRegression(max_iter=1000),  # 增加最大迭代次数
            'params': {
                'C': [0.01, 0.1, 1.0],  # 减少和调整正则化参数范围
                'penalty': ['l2'],  # 只使用 L2 正则化
                'solver': ['lbfgs'],  # 使用更稳定的求解器
            }
        },
        'gradient_boosting': {
            'model': GradientBoostingClassifier(),
            'params': {
                'n_estimators': [100, 200, 300],
                'learning_rate': [0.01, 0.1, 0.3],
                'max_depth': [3, 4, 5]
            }
        },
        'random_forest': {
            'model': RandomForestClassifier(),
            'params': {
                'n_estimators': [10, 20,30],
                'max_depth': [1, 5, 6],
                'min_samples_leaf': [1, 2, 4]
            }
        },
        'svm': {
            'model': SVC(probability=True),  # 启用概率估计
            'params': {
                'C': [0.001, 0.01, 0.1],
                'gamma': ['scale', 'auto', 0.1]
            }
        },
        'neural_network': {
            'model': MLPClassifier(max_iter=1000),  # 增加最大迭代次数
            'params': {
                'hidden_layer_sizes': [(50,), (100,)],
                'activation': ['relu', 'tanh'],
                'alpha': [0.0001, 0.001]
            }
        }
    }

    best_models = {}
    results = {}

    for name, model_info in models.items():
        print(f"\nTraining {name}...")

        # 网格搜索
        grid_search = GridSearchCV(
            model_info['model'],
            model_info['params'],
            cv=5,
            scoring='accuracy',
            n_jobs=-1
        )
        grid_search.fit(X_train, y_train)

        # 获取最佳模型
        best_model = grid_search.best_estimator_
        best_models[name] = best_model

        # 交叉验证
        cv_scores = cross_val_score(best_model, X_train, y_train, cv=5)

        # 在测试集上评估
        y_pred = best_model.predict(X_test)

        # 收集结果
        results[name] = {
            'best_params': grid_search.best_params_,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'test_accuracy': accuracy_score(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }

        # 打印结果
        print(f"\nResults for {name}:")
        print(f"Best parameters: {results[name]['best_params']}")
        print(f"Cross-validation accuracy: {results[name]['cv_mean']:.3f} (+/- {results[name]['cv_std'] * 2:.3f})")
        print(f"Test accuracy: {results[name]['test_accuracy']:.3f}")
        print("\nClassification Report:")
        print(results[name]['classification_report'])

    return best_models, results


def save_models(models, scaler, output_dir):
    """保存所有模型和数据预处理器"""
    os.makedirs(output_dir, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, f"{output_dir}/{name}_model.joblib")
    joblib.dump(scaler, f"{output_dir}/scaler.joblib")


def compare_models(results, output_dir):
    """比较不同模型的性能并保存结果"""
    # 提取准确率和AUC值
    model_names = list(results.keys())
    accuracies = [results[name]['test_accuracy'] for name in model_names]

    # 创建比较图表
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, accuracies)

    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                 f'{height:.3f}', ha='center', va='bottom')

    plt.title('Model Accuracy Comparison')
    plt.xlabel('Model')
    plt.ylabel('Test Accuracy')
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # 保存图表
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_comparison.png'))
    plt.close()

    # 保存结果到CSV文件
    comparison_data = []
    for name in model_names:
        comparison_data.append({
            'Model': name,
            'CV Accuracy': results[name]['cv_mean'],
            'CV Std': results[name]['cv_std'],
            'Test Accuracy': results[name]['test_accuracy'],
            'Best Parameters': str(results[name]['best_params'])
        })

    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_csv(os.path.join(output_dir, 'model_comparison.csv'), index=False)


def main():
    # 设置文件路径和输出目录
    training_data_path = '/data3/xutianrui/Pengxiaojin/exercise2/3.15.1/EP4.csv'  # 替换为你的CSV文件路径
    output_dir = '/data3/xutianrui/Pengxiaojin/exercise2/3.15.1/'  # 模型和图形输出目录

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 加载和预处理训练数据
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(training_data_path)

    # 训练和评估模型
    best_models, results = train_and_evaluate_models(X_train, X_test, y_train, y_test)

    # 绘制并保存ROC曲线
    plot_roc_curves(best_models, X_test, y_test, output_dir)

    # 绘制并保存混淆矩阵
    plot_confusion_matrices(best_models, X_test, y_test, output_dir)

    # 比较模型性能
    compare_models(results, output_dir)

    # 保存模型
    save_models(best_models, scaler, output_dir)

    print("\nAll models have been trained, evaluated, and saved successfully.")
    print(f"Results and model files are saved in: {output_dir}")


if __name__ == "__main__":
    main()