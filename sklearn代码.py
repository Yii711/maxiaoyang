# -*- coding: utf-8 -*-
"""
文件1：main_sklearn.py 【sklearn实现部分 30分】
依赖环境：
python >=3.9
numpy、pandas、matplotlib、seaborn、scikit‑learn
数据集放置： ./data/PRSA_data_2010.1.1‑2014.12.31.csv
"""
import pandas as pd
import numpy as np
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.base import BaseEstimator, RegressorMixin

# 设置中文显示，解决负号乱码
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings("ignore")
seed = 42


# 自定义梯度下降线性回归，继承sklearn基类，方便统一调用
class GDLinearRegression(BaseEstimator, RegressorMixin):
    def __init__(self, lr=0.005, epochs=8000):
        self.lr = lr  # 学习率
        self.epochs = epochs  # 迭代次数
        self.w = None  # 权重
        self.b = None  # 偏置

    def fit(self, X, y):
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0
        # 梯度下降迭代更新参数
        for i in range(self.epochs):
            y_pred = X @ self.w + self.b
            dw = (1 / n) * X.T @ (y_pred - y)
            db = (1 / n) * np.sum(y_pred - y)
            self.w -= self.lr * dw
            self.b -= self.lr * db
        return self

    def predict(self, X):
        return X @ self.w + self.b


# 数据读取、清洗、特征工程、标准化、PCA处理
def load_data(file_path):
    df = pd.read_csv(file_path)
    df = df.drop("No", axis=1)
    # 删除pm2.5为空的样本，浓度不能为负
    df = df.dropna(subset=["pm2.5"])
    df = df[df["pm2.5"] >= 0]

    # 数值型缺失值用中位数填充，不容易受异常值影响
    for col in df.columns:
        if col != "pm2.5" and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())

    # 风向独热编码，去掉一列避免多重共线性
    df = pd.get_dummies(df, columns=["cbwd"], drop_first=True)
    y = df["pm2.5"]
    X = df.drop("pm2.5", axis=1)
    feature_names = X.columns

    # 划分训练集、测试集，7:3划分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, shuffle=True
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # PCA保留95%方差信息，实现降维
    pca = PCA(n_components=0.95, random_state=seed)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    print("样本总数：", df.shape[0])
    print("原始特征数：", X_train_scaled.shape[1], "PCA降维后特征数：", X_train_pca.shape[1])
    print("PCA累计方差解释率：", np.sum(pca.explained_variance_ratio_), "\n")
    return X_train_scaled, X_test_scaled, X_train_pca, X_test_pca, y_train, y_test, feature_names


# 模型训练+测试，输出评估指标：MSE、RMSE、测试集R2、5折交叉验证R2
def test_model(model, X_train, X_test, y_train, y_test, name, pca_flag):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    cv_r2 = cross_val_score(model, X_train, y_train, cv=5, scoring="r2").mean()

    res = {
        "model": name,
        "use_pca": pca_flag,
        "MSE": round(mse, 2),
        "RMSE": round(rmse, 2),
        "R2_test": round(r2, 4),
        "R2_cv": round(cv_r2, 4)
    }
    print(f"{name:12s} | PCA={pca_flag} | MSE:{mse:.2f} RMSE:{rmse:.2f} R2_test:{r2:.4f} cv_R2:{cv_r2:.4f}")
    return res, y_pred


# 绘制真实值与预测值散点对比图，红色虚线代表理想预测
def draw_scatter(y_true, y_pred, title, save_name):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.3)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--", lw=2, label="理想预测线")
    plt.xlabel("真实PM2.5浓度")
    plt.ylabel("预测PM2.5浓度")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_name, dpi=150)
    plt.show()


# 绘制学习曲线，观察模型是否过拟合/欠拟合
def draw_learning_curve(estimator, X, y, title, save_name):
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=5, n_jobs=-1, random_state=seed,
        train_sizes=np.linspace(0.1, 1.0, 10), scoring="r2"
    )
    train_mean = np.mean(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)

    plt.figure(figsize=(8, 5))
    plt.plot(train_sizes, train_mean, 'o-', label="训练集 R2")
    plt.plot(train_sizes, test_mean, 'o-', label="验证集 R2")
    plt.title(title)
    plt.xlabel("训练样本数量")
    plt.ylabel("R2 得分")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_name, dpi=150)
    plt.show()


if __name__ == "__main__":
    file_path = "./data/PRSA_data_2010.1.1-2014.12.31.csv"
    Xtr, Xte, Xtr_pca, Xte_pca, ytr, yte, feature_names = load_data(file_path)

    # 一共4种模型，分别在原始特征、PCA降维特征上对比
    models = [
        ("自编梯度下降LR", GDLinearRegression(lr=0.005, epochs=8000)),
        ("sklearn线性回归", LinearRegression()),
        ("随机森林", RandomForestRegressor(n_estimators=100, random_state=seed)),
        ("MLP神经网络", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=seed))
    ]

    result_list = []
    rf_pred_raw = None

    print("-------- 使用原始特征训练 --------")
    for name, m in models:
        ret, pred = test_model(m, Xtr, Xte, ytr, yte, name, False)
        result_list.append(ret)
        if name == "随机森林":
            rf_pred_raw = pred

    print("\n-------- 使用PCA降维特征训练 --------")
    for name, m in models:
        ret, pred = test_model(m, Xtr_pca, Xte_pca, ytr, yte, name, True)
        result_list.append(ret)

    # 保存全部实验结果到csv，方便写报告
    df_out = pd.DataFrame(result_list)
    df_out.to_csv("实验结果汇总.csv", index=False, encoding="utf-8-sig")
    print("\n结果已保存至 实验结果汇总.csv")
    print(df_out.to_string(index=False))

    draw_scatter(yte, rf_pred_raw, "随机森林(原始特征)：真实值-预测值对比", "scatter_rf.png")
    draw_learning_curve(
        RandomForestRegressor(n_estimators=100, random_state=seed),
        Xtr, ytr, "随机森林模型学习曲线", "learning_curve_rf.png"
    )

    # 网格搜索，对随机森林超参数调优
    print("\n-------- 随机森林网格搜索调参 --------")
    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [8, 12, None],
        "min_samples_split": [2, 5]
    }
    rf = RandomForestRegressor(random_state=seed)
    search = GridSearchCV(rf, param_grid, cv=5, scoring="r2", n_jobs=-1)
    search.fit(Xtr, ytr)
    print("搜索得到最优参数：", search.best_params_)
    print("交叉验证最优 R2：", round(search.best_score_, 4))

    best_rf = search.best_estimator_
    pred_best = best_rf.predict(Xte)
    mse_best = mean_squared_error(yte, pred_best)
    rmse_best = np.sqrt(mse_best)
    r2_best = r2_score(yte, pred_best)
    print("调优后测试集 MSE:", round(mse_best, 2))
    print("调优后测试集 RMSE:", round(rmse_best, 2))
    print("调优后测试集 R2:", round(r2_best, 4))

    draw_scatter(yte, pred_best, "调优后随机森林：真实值-预测值对比", "scatter_rf_tuned.png")

    # 相关性热力图，观察特征之间、特征与pm2.5线性相关程度
    df_corr = pd.DataFrame(Xtr, columns=feature_names)
    df_corr["pm2.5"] = ytr.values
    corr_mat = df_corr.corr()

    plt.figure(figsize=(13, 11))
    sns.heatmap(
        corr_mat,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        fmt=".2f",
        annot=True,
        annot_kws={"size": 6},
        linewidths=0.3,
        cbar_kws={"shrink": 0.8}
    )
    plt.title("特征相关性热力图", fontsize=14, pad=15)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("corr_heatmap.png", dpi=150, bbox_inches="tight")
    plt.show()

    # 随机森林特征重要性，选出贡献最高的前12个特征绘图
    imp = best_rf.feature_importances_
    imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": imp
    }).sort_values("importance", ascending=False).head(12)

    plt.figure(figsize=(10, 6))
    sns.barplot(data=imp_df, x="importance", y="feature")
    plt.title("随机森林-特征重要性Top12")
    plt.xlabel("重要性得分")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.show()
    # 随机森林残差散点图（原始特征）
    residual = yte - rf_pred_raw
    plt.figure(figsize=(7, 6))
    plt.scatter(yte, residual, alpha=0.3)
    # 红色虚线：残差为0基准线
    plt.axhline(y=0, color="r", linestyle="--")
    plt.title("图7 随机森林残差分析")
    plt.xlabel("真实PM2.5浓度")
    plt.ylabel("残差(真实 - 预测)")
    plt.tight_layout()
    plt.savefig("residual_rf.png", dpi=150)
    plt.show()


