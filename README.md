# Classroom Focus Detection

这是当前课堂专注度检测项目的主工作区。

现在工作区按 6 块看就够了：

- `pipeline/`：主流程脚本，已经按步骤编号
- `labeling_app/`：P1 clip 标注工具
- `data/`：原始视频、抽帧、人脸、特征、标签
- `output/`：模型、指标、预测结果
- `visualization/`：混淆矩阵等图像结果
- `assets/`：阶段二需要的 Dlib 模型文件

## 当前 pipeline 顺序

### 阶段一：只用表情特征

- `step1_extract_frames.py`
- `step2_mtcnn_faces.py`
- `step3_resnet_features.py`
- `step4_build_windows.py`
- `step5_split_videos.py`
- `step6_train_svm.py`
- `step7_predict_video.py`
- `step8_run_phase1.py`

### 阶段二：按任务书补全多模态

- `step9_check_dlib_env.py`
- `step10_dlib_landmarks.py`
- `step11_head_pose.py`
- `step12_eye_motion.py`
- `step13_build_multimodal_windows.py`
- `step14_train_concat_fusion.py`
- `step15_train_attention_fusion.py`
- `step16_run_phase2.py`

## 每一步是干什么的

### Step 1：抽帧

文件：[step1_extract_frames.py](/d:/Classroom_Focus_Detection/pipeline/step1_extract_frames.py)

作用：
- 读取 `data/raw_videos/` 里的原始课堂视频
- 按设定帧率抽帧
- 做基础图像预处理

输出：
- `data/frames/<video_id>/`
- `data/processed/frame_index.csv`

### Step 2：MTCNN 多人检测和裁脸

文件：[step2_mtcnn_faces.py](/d:/Classroom_Focus_Detection/pipeline/step2_mtcnn_faces.py)

作用：
- 在课堂帧中检测多张人脸
- 保存每张脸的裁剪图
- 给同一学生分配基础 `track_id`

输出：
- `data/mtcnn_faces/<video_id>/`
- `data/processed/mtcnn_detections.csv`

### Step 3：ResNet18 表情特征

文件：[step3_resnet_features.py](/d:/Classroom_Focus_Detection/pipeline/step3_resnet_features.py)

作用：
- 对每张脸提取 512 维表情特征

输出：
- `data/features/expression_frame_features_keep.parquet`

### Step 4：构建 3 秒表情窗口

文件：[step4_build_windows.py](/d:/Classroom_Focus_Detection/pipeline/step4_build_windows.py)

作用：
- 把逐帧表情特征聚合成 3 秒窗口
- 结合人工标签形成阶段一训练样本

输出：
- `data/features/expression_window_features_p1.parquet`
- `data/processed/window_feature_audit_p1.csv`

### Step 5：按视频划分训练集、验证集、测试集

文件：[step5_split_videos.py](/d:/Classroom_Focus_Detection/pipeline/step5_split_videos.py)

作用：
- 防止同一视频泄漏到不同集合

输出：
- `data/splits/video_splits_p1.json`

### Step 6：训练阶段一 SVM

文件：[step6_train_svm.py](/d:/Classroom_Focus_Detection/pipeline/step6_train_svm.py)

作用：
- 用阶段一的表情窗口训练线性 SVM

输出：
- `output/phase1_p1/svm_pipeline.joblib`
- `output/phase1_p1/metrics.json`
- `output/phase1_p1/misclassified_windows.csv`
- `visualization/phase1_p1/confusion_matrix.png`

### Step 7：单视频离线预测

文件：[step7_predict_video.py](/d:/Classroom_Focus_Detection/pipeline/step7_predict_video.py)

作用：
- 对一个新视频做离线窗口预测

### Step 8：一键跑完整阶段一

文件：[step8_run_phase1.py](/d:/Classroom_Focus_Detection/pipeline/step8_run_phase1.py)

作用：
- 顺序执行 Step 1 到 Step 6

### Step 9：检查 Dlib 环境

文件：[step9_check_dlib_env.py](/d:/Classroom_Focus_Detection/pipeline/step9_check_dlib_env.py)

作用：
- 检查 `dlib` 是否安装
- 检查 `assets/dlib/shape_predictor_68_face_landmarks.dat` 是否存在

输出：
- `output/phase2/dlib_gate_report.json`

### Step 10：Dlib 68 点关键点提取

文件：[step10_dlib_landmarks.py](/d:/Classroom_Focus_Detection/pipeline/step10_dlib_landmarks.py)

作用：
- 在 MTCNN 检出的人脸框上运行 Dlib 68 点

输出：
- `data/features/dlib_landmarks_p1.parquet`
- `data/processed/dlib_landmark_audit_p1.csv`

### Step 11：头姿特征

文件：[step11_head_pose.py](/d:/Classroom_Focus_Detection/pipeline/step11_head_pose.py)

作用：
- 用 68 点和 `solvePnP` 计算 `pitch / yaw / roll`

输出：
- `data/features/head_pose_frame_features_p1.parquet`

### Step 12：眼动特征

文件：[step12_eye_motion.py](/d:/Classroom_Focus_Detection/pipeline/step12_eye_motion.py)

作用：
- 用 Dlib 眼部关键点计算 `EAR`
- 为后面的眨眼频率和闭眼时长做准备

输出：
- `data/features/eye_motion_frame_features_p1.parquet`

### Step 13：构建多模态 3 秒窗口

文件：[step13_build_multimodal_windows.py](/d:/Classroom_Focus_Detection/pipeline/step13_build_multimodal_windows.py)

作用：
- 聚合表情、头姿、眼动三种特征
- 生成阶段二训练样本

输出：
- `data/features/multimodal_window_features_p1.parquet`
- `data/processed/multimodal_window_audit_p1.csv`

### Step 14：特征拼接融合

文件：[step14_train_concat_fusion.py](/d:/Classroom_Focus_Detection/pipeline/step14_train_concat_fusion.py)

作用：
- 训练单模态和特征拼接模型
- 对比 `SVM / Random Forest / MLP`

输出：
- `output/phase2_concat/metrics.json`
- `output/phase2_concat/comparison_table.csv`
- `output/phase2_concat/best_concat_model.joblib`
- `visualization/phase2_concat/confusion_matrix.png`

### Step 15：决策层注意力加权融合

文件：[step15_train_attention_fusion.py](/d:/Classroom_Focus_Detection/pipeline/step15_train_attention_fusion.py)

作用：
- 先训练三个单模态分类器
- 再用小型 gating 网络学习三个模态的 softmax 权重

输出：
- `output/phase2_attention/metrics.json`
- `output/phase2_attention/attention_gate.pt`
- `output/phase2_attention/attention_predictions.csv`
- `visualization/phase2_attention/confusion_matrix.png`

### Step 16：一键跑完整阶段二

文件：[step16_run_phase2.py](/d:/Classroom_Focus_Detection/pipeline/step16_run_phase2.py)

作用：
- 顺序执行 Step 9 到 Step 15

## 常用命令

### 阶段一

```powershell
py -3.12 pipeline\step1_extract_frames.py --config configs\default.json
D:\anaconda\envs\pytorch\python.exe pipeline\step2_mtcnn_faces.py --config configs\pytorch_cuda_multiface.json
D:\anaconda\envs\pytorch\python.exe pipeline\step3_resnet_features.py --config configs\pytorch_cuda_multiface.json --detections-csv data\processed\mtcnn_detections_keep.csv --output data\features\expression_frame_features_keep.parquet
py -3.12 pipeline\step4_build_windows.py --config configs\pytorch_cuda_multiface.json --frame-features data\features\expression_frame_features_keep.parquet --annotations data\annotations\p1_clip_labels.csv --output data\features\expression_window_features_p1.parquet --audit-csv data\processed\window_feature_audit_p1.csv
py -3.12 pipeline\step5_split_videos.py --config configs\default.json --window-features data\features\expression_window_features_p1.parquet --output data\splits\video_splits_p1.json
py -3.12 pipeline\step6_train_svm.py --config configs\default.json --window-features data\features\expression_window_features_p1.parquet --splits data\splits\video_splits_p1.json --output-dir output\phase1_p1 --model-out output\phase1_p1\svm_pipeline.joblib --metrics-out output\phase1_p1\metrics.json
```

一键跑阶段一：

```powershell
py -3.12 pipeline\step8_run_phase1.py --config configs\default.json
```

### 阶段二

先检查 Dlib：

```powershell
D:\anaconda\envs\pytorch\python.exe pipeline\step9_check_dlib_env.py --config configs\pytorch_cuda_multiface.json
```

如果通过，再顺序执行：

```powershell
D:\anaconda\envs\pytorch\python.exe pipeline\step10_dlib_landmarks.py --config configs\pytorch_cuda_multiface.json
py -3.12 pipeline\step11_head_pose.py --config configs\pytorch_cuda_multiface.json
py -3.12 pipeline\step12_eye_motion.py --config configs\pytorch_cuda_multiface.json
py -3.12 pipeline\step13_build_multimodal_windows.py --config configs\pytorch_cuda_multiface.json
py -3.12 pipeline\step14_train_concat_fusion.py --config configs\pytorch_cuda_multiface.json
py -3.12 pipeline\step15_train_attention_fusion.py --config configs\pytorch_cuda_multiface.json
```

一键跑阶段二：

```powershell
py -3.12 pipeline\step16_run_phase2.py --config configs\pytorch_cuda_multiface.json
```

## 标注工具

`labeling_app/` 下是 P1 clip 标注工具：

- `build_p1_clips.py`
- `label_app.py`

启动标注器：

```powershell
D:\anaconda\envs\pytorch\python.exe labeling_app\label_app.py --manifest data\annotations\p1_clip_manifest.csv --output data\annotations\p1_clip_labels.csv
```

快捷键：

- `1`：专注
- `0`：不专注
- `s`：跳过，落盘为 `-1`
- `u`：撤销上一条
- `space`：暂停 / 继续
- `r`：重播当前 clip
- `q`：退出

## 环境说明

- `py -3.12`：抽帧、构窗、划分、训练
- `D:\anaconda\envs\pytorch\python.exe`：MTCNN、ResNet18、Dlib 检查、标注器

阶段二额外要求：

- 安装 `dlib`
- 准备 [assets/dlib/README.md](/d:/Classroom_Focus_Detection/assets/dlib/README.md) 里说明的 `shape_predictor_68_face_landmarks.dat`

依赖安装：

```powershell
D:\anaconda\envs\pytorch\python.exe -m pip install "PyQt5>=5.15" "dlib>=19.24.0"
```
