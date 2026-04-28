# Find-QQHead

QQ头像相似度匹配工具 - 基于图像特征算法搜索相似QQ头像

## 功能

- 输入目标头像图片
- 在指定QQ号范围内搜索相似头像
- 多特征综合匹配（均值哈希、感知哈希、颜色直方图、结构相似性）

## 依赖

```bash
pip install opencv-python numpy pillow scikit-image
```

## 使用

1. 将目标头像保存到 `target/target.jpg`
2. 修改 `main.py` 中的起始QQ号范围
3. 运行：
```bash
python main.py
```

## 算法

本项目使用多种图像特征进行相似度匹配：

1. **均值哈希 (AHASH)** - 基于像素平均值
2. **感知哈希 (PHASH)** - 基于DCT变换
3. **颜色直方图** - HSV空间的颜色分布
4. **结构相似性 (SSIM)** - 图像结构特征

加权综合评分，权重可根据实际效果调整。

## License

MIT
