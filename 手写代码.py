# -*- coding: utf-8 -*-
"""
self_gd_lr.py 自编梯度下降线性回归
自主实现线性回归的梯度下降训练逻辑，不使用sklearn内部回归求解器。
仅依靠numpy完成矩阵运算。
数据集放在 ./data/PRSA_data_2010.1.1‑2014.12.31.csv
"""
import numpy as np
import pandas as pd
# 仅使用划分、标准化、评估指标工具，不导入回归求解相关接口
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

RANDOM_SEED = 42


class GDLinearRegression:
    """
    手写梯度下降实现线性回归
    fit方法完成模型训练，predict实现预测。
    w代表各特征权重，b为偏置。
    """

    def __init__(self, lr=0.01, epochs=5000):
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = None

    def fit(self, X, y):
        """根据训练数据迭代更新权重与偏置"""
        n_samples, n_feature = X.shape
        # 权重初始化为0
        self.w = np.zeros(n_feature)
        self.b = 0.0

        for _ in range(self.epochs):
            # 计算当前预测结果
            y_pred = np.dot(X, self.w) + self.b
            # 求解梯度
            grad_w = (1.0 / n_samples) * np.dot(X.T, (y_pred - y))
            grad_b = (1.0 / n_samples) * np.sum(y_pred - y)
            # 梯度下降更新参数
            self.w = self.w - self.lr * grad_w
            self.b = self.b - self.lr * grad_b

    def predict(self, X):
        """输入特征，输出预测值"""
        return np.dot(X, self.w) + self.b


def load_preprocess(file_path):
    """
    读取并处理PM2.5数据集，和sklearn版本代码保持同样处理逻辑，
    保证两组实验对比条件一致。
    """
    df = pd.read_csv(file_path)
    # 删掉无用序号列
    df.drop(["No"], axis=1, inplace=True)
    # 删除标签为空的样本
    df = df.dropna(subset=["pm2.5"])
    # pm2.5不能为负数，过滤异常监测数据
    df = df[df["pm2.5"] >= 0].copy()

    # 数值列用中位数填充缺失
    num_columns = ["year", "month", "day", "hour", "DEWP", "TEMP", "PRES", "Iws", "Is", "Ir"]
    for col in num_columns:
        df[col] = df[col].fillna(df[col].median())

    # 风向做独热编码
    df = pd.get_dummies(df, columns=["cbwd"], drop_first=True)

    y_data = df["pm2.5"]
    x_data = df.drop("pm2.5", axis=1)

    # 划分训练集、测试集
    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_data, test_size=0.3, random_state=RANDOM_SEED
    )
    # 标准化特征，梯度下降对特征尺度比较敏感
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    return x_train_scaled, x_test_scaled, y_train, y_test


if __name__ == "__main__":
    data_file = "./data/PRSA_data_2010.1.1-2014.12.31.csv"
    X_train, X_test, y_train, y_test = load_preprocess(data_file)

    print("------开始训练自编梯度下降线性回归------")
    model = GDLinearRegression(lr=0.01, epochs=5000)
    model.fit(X_train, y_train)
    y_predict = model.predict(X_test)

    # 在测试集上计算各项误差
    mse = mean_squared_error(y_test, y_predict)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_predict)

    print(f"测试集 MSE：{round(mse, 2)}")
    print(f"测试集 RMSE：{round(rmse, 2)}")
    print(f"测试集 R2：{round(r2, 4)}")

    # 把结果保存csv，方便后续和sklearn线性回归对比
    res_df = pd.DataFrame({
        "model_name": ["自编梯度下降LR"],
        "MSE": [round(mse, 2)],
        "RMSE": [round(rmse, 2)],
        "R2_test": [round(r2, 4)]
    })
    res_df.to_csv("自编LR实验结果.csv", index=False, encoding="utf-8-sig")
    print("\n计算结果已保存到：自编LR实验结果.csv")
