#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MNIST 手写数字识别（CNN + 可视化预测）
自动下载数据集、训练模型、并展示预测结果。
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['Arial Unicode MS']  # Mac 系统自带
rcParams['axes.unicode_minus'] = False
# ---------------------------
# 1. 下载 MNIST 数据集
# ---------------------------
print("正在下载 MNIST 数据集...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# 归一化并调整形状
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = x_train[..., tf.newaxis]
x_test = x_test[..., tf.newaxis]

print(f"训练样本数: {len(x_train)}，测试样本数: {len(x_test)}")

# ---------------------------
# 2. 构建 CNN 模型
# ---------------------------
model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.summary()

# ---------------------------
# 3. 编译模型
# ---------------------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ---------------------------
# 4. 训练模型
# ---------------------------
print("\n开始训练模型...")
model.fit(x_train, y_train, batch_size=64, epochs=5, validation_split=0.1)

# ---------------------------
# 5. 评估模型
# ---------------------------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"\n测试集准确率: {test_acc:.4f}")

# ---------------------------
# 6. 保存模型
# ---------------------------
model.save("mnist_cnn_model.h5")
print("模型已保存到 mnist_cnn_model.h5")

# ---------------------------
# 7. 可视化预测结果
# ---------------------------
print("\n展示部分预测结果...")

# 随机挑选 10 张图片
num_images = 10
idx = np.random.choice(len(x_test), num_images, replace=False)
images = x_test[idx]
labels = y_test[idx]

predictions = model.predict(images)
predicted_labels = np.argmax(predictions, axis=1)

plt.figure(figsize=(12, 4))
for i in range(num_images):
    plt.subplot(2, 5, i + 1)
    plt.imshow(images[i].squeeze(), cmap='gray')
    color = 'green' if predicted_labels[i] == labels[i] else 'red'
    plt.title(f"预测: {predicted_labels[i]}\n真实: {labels[i]}", color=color)
    plt.axis('off')

plt.tight_layout()
plt.show()
