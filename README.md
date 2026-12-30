# 水果图像识别系统

基于 PyTorch ResNet18 迁移学习的五类水果图像分类项目，包含数据划分、三组对照实验、TensorBoard 训练日志和 Flask Web 推理页面。

## 1. 项目信息
- 课程：深度学习案例
- 任务：图像分类（5 类：苹果、香蕉、葡萄、橙子、草莓）
- 数据：fruit30 公开数据集的真实场景子集（来源与授权说明见设计报告第 3 节）
- 源码仓库：见 `source_repository.txt`

## 2. 环境安装
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# CPU 版 PyTorch（无 NVIDIA GPU 时）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# 其余依赖
pip install -r requirements.txt
```

## 3. 数据集整理
原始图片按类别放入一个目录，例如：
```
fruits_raw/
├─ apple/*.jpg
├─ banana/*.jpg
├─ grape/*.jpg
├─ orange/*.jpg
└─ strawberry/*.jpg
```
然后运行划分脚本（自动去重、按 7:1.5:1.5 分层划分、生成 `dataset_manifest.csv` 和样例图）：
```bash
python src/prepare_data.py --source D:/fruits_raw
```
没有现成数据时可以先用 `--demo` 生成少量样例图跑通流程：
```bash
python src/prepare_data.py --demo
```

## 4. 训练（三组实验）
```bash
python src/train.py --exp E1_baseline_cnn
python src/train.py --exp E2_resnet18_frozen
python src/train.py --exp E3_resnet18_finetune
# 或一次跑完
python src/train.py --all
```
最佳权重按验证集 Macro-F1 保存到 `models/best_model.pth`，配置写入 `models/model_config.json`。

## 5. 评估
```bash
python src/evaluate.py
```
输出测试集准确率、Macro-P/R/F1、混淆矩阵 `models/confusion_matrix.png`、案例 `models/error_analysis.json`。

## 6. TensorBoard
```bash
tensorboard --logdir runs --port 6006
```
浏览器访问 http://localhost:6006 ，可查看三组实验的 Loss、Accuracy、F1、学习率曲线。

## 7. 单图推理
```bash
python src/predict.py dataset/samples/sample_apple_0.jpg
```

## 8. 前端启动
```bash
python src/app.py
```
浏览器访问 http://127.0.0.1:5000 ，上传图片查看类别、置信度、Top-3 与推理耗时。

接口：
| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 首页 |
| POST | `/predict` | 上传图片并返回预测 JSON |
| GET | `/health` | 健康检查 |
| GET | `/model-info` | 模型名称、类别、输入尺寸 |

## 9. 模型文件说明
- 最佳权重：`models/best_model.pth`（state_dict，来自实验 E3_resnet18_finetune）
- 配置：`models/model_config.json`（类别顺序、输入尺寸、归一化参数、参数量）
- 模型结构：`src/model.py`，训练与推理共用同一份定义

## 10. 结果与说明
- 最终模型 E3 测试集 Top-1 准确率 98.70%，验证集 Macro-F1 0.9590（详见设计报告）。
- CPU 训练较慢，三组实验建议分次运行，可先用 `--epochs 2 --max-batches 3` 做快速验证。
- 对类别之外的图片模型仍会返回 Top-3 结果，但置信度通常较低，实际使用时应设置阈值提示人工确认。
