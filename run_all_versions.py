# # 파일 이름: run_all_versions_final.py

# import torch
# import torch.nn as nn
# from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
# from torchvision import transforms
# from torchvision.models import resnet18, ResNet18_Weights
# import os
# from PIL import Image
# import numpy as np
# from tqdm import tqdm
# import datetime
# from torch.utils.tensorboard import SummaryWriter
# from sklearn.model_selection import KFold
# from sklearn.metrics import confusion_matrix, classification_report
# import seaborn as sns
# import matplotlib.pyplot as plt
# import argparse

# # ======================================================================================
# # STEP 1: 데이터셋 클래스 정의 (2종류)
# # ======================================================================================

# # Version 1, 3 용 데이터셋 (MD Only)
# class DatasetMD(Dataset):
#     """Micro-Doppler 이미지만 로드하는 데이터셋"""
#     def __init__(self, md_dir, transform=None):
#         self.md_dir = md_dir
#         self.transform = transform
#         self.samples = []
#         self.class_to_idx = {}
#         self.idx_to_class = {}
#         class_names = sorted(os.listdir(md_dir))
#         for i, class_name in enumerate(class_names):
#             self.class_to_idx[class_name] = i
#             self.idx_to_class[i] = class_name
#             md_class_path = os.path.join(md_dir, class_name)
#             for img_name in sorted(os.listdir(md_class_path)):
#                 md_img_path = os.path.join(md_class_path, img_name)
#                 self.samples.append((md_img_path, i))

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         md_img_path, label = self.samples[idx]
#         md_image = Image.open(md_img_path).convert("RGB")
#         if self.transform:
#             md_image = self.transform(md_image)
#         return md_image, label

# # Version 2, 4 용 데이터셋 (MD + Phase Fusion)
# class DatasetFusion(Dataset):
#     """Micro-Doppler와 Phase 이미지를 함께 로드하는 데이터셋"""
#     def __init__(self, md_dir, phase_dir, transform=None):
#         self.md_dir = md_dir
#         self.phase_dir = phase_dir
#         self.transform = transform
#         self.samples = []
#         self.class_to_idx = {}
#         self.idx_to_class = {}
#         class_names = sorted(os.listdir(md_dir))
#         for i, class_name in enumerate(class_names):
#             self.class_to_idx[class_name] = i
#             self.idx_to_class[i] = class_name
#             md_class_path = os.path.join(md_dir, class_name)
#             phase_class_path = os.path.join(phase_dir, class_name)
#             for img_name in sorted(os.listdir(md_class_path)):
#                 md_img_path = os.path.join(md_class_path, img_name)
#                 phase_img_path = os.path.join(phase_class_path, img_name)
#                 if os.path.exists(phase_img_path):
#                     self.samples.append((md_img_path, phase_img_path, i))

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         md_img_path, phase_img_path, label = self.samples[idx]
#         md_image = Image.open(md_img_path).convert("RGB")
#         phase_image = Image.open(phase_img_path).convert("RGB")
#         if self.transform:
#             md_image = self.transform(md_image)
#             phase_image = self.transform(phase_image)
#         return md_image, phase_image, label

# # ======================================================================================
# # STEP 2: 모델 아키텍처 정의 (4종류)
# # ======================================================================================

# # Version 1: ResNet (MD Only)
# def ModelV1_ResNet(num_classes):
#     model = resnet18(weights=ResNet18_Weights.DEFAULT)
#     num_ftrs = model.fc.in_features
#     model.fc = nn.Linear(num_ftrs, num_classes)
#     return model

# # Version 2: Two-Branch ResNet (Fusion)
# class ModelV2_ResNetFusion(nn.Module):
#     def __init__(self, num_classes):
#         super().__init__()
#         self.md_branch = resnet18(weights=ResNet18_Weights.DEFAULT)
#         md_in_features = self.md_branch.fc.in_features
#         self.md_branch.fc = nn.Identity()
#         self.phase_branch = resnet18(weights=ResNet18_Weights.DEFAULT)
#         phase_in_features = self.phase_branch.fc.in_features
#         self.phase_branch.fc = nn.Identity()
#         self.fusion_head = nn.Sequential(
#             nn.Linear(md_in_features + phase_in_features, 512),
#             nn.ReLU(),
#             nn.Dropout(0.5),
#             nn.Linear(512, num_classes)
#         )
#     def forward(self, md_image, phase_image):
#         md_features = self.md_branch(md_image)
#         phase_features = self.phase_branch(phase_image)
#         combined_features = torch.cat((md_features, phase_features), dim=1)
#         output = self.fusion_head(combined_features)
#         return output

# # Version 3: ResNet + LSTM (MD Only)
# class ModelV3_ResNetLSTM(nn.Module):
#     def __init__(self, num_classes, lstm_hidden_size=256, lstm_layers=2):
#         super().__init__()
#         resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
#         self.backbone = nn.Sequential(*list(resnet.children())[:-2])
#         self.lstm = nn.LSTM(
#             input_size=512, hidden_size=lstm_hidden_size,
#             num_layers=lstm_layers, batch_first=True
#         )
#         self.fc = nn.Linear(lstm_hidden_size, num_classes)
#     def forward(self, x):
#         features = self.backbone(x)
#         B, C, H, W = features.size()
#         features_seq = features.view(B, C, H * W).permute(0, 2, 1)
#         _, (h_n, _) = self.lstm(features_seq)
#         last_hidden_state = h_n[-1]
#         output = self.fc(last_hidden_state)
#         return output

# # Version 4: Two-Branch ResNet + LSTM (Fusion)
# class ModelV4_ResNetLSTMFusion(nn.Module):
#     def __init__(self, num_classes, lstm_hidden_size=256, lstm_layers=2):
#         super().__init__()
#         md_resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
#         self.md_backbone = nn.Sequential(*list(md_resnet.children())[:-2])
#         self.md_lstm = nn.LSTM(input_size=512, hidden_size=lstm_hidden_size, num_layers=lstm_layers, batch_first=True)
#         phase_resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
#         self.phase_backbone = nn.Sequential(*list(phase_resnet.children())[:-2])
#         self.phase_lstm = nn.LSTM(input_size=512, hidden_size=lstm_hidden_size, num_layers=lstm_layers, batch_first=True)
#         self.fusion_head = nn.Sequential(
#             nn.Linear(lstm_hidden_size * 2, 512),
#             nn.ReLU(),
#             nn.Dropout(0.5),
#             nn.Linear(512, num_classes)
#         )
#     def forward(self, md_image, phase_image):
#         md_features = self.md_backbone(md_image)
#         B, C, H, W = md_features.size()
#         md_seq = md_features.view(B, C, H * W).permute(0, 2, 1)
#         _, (md_h_n, _) = self.md_lstm(md_seq)
#         md_lstm_out = md_h_n[-1]
#         phase_features = self.phase_backbone(phase_image)
#         B, C, H, W = phase_features.size()
#         phase_seq = phase_features.view(B, C, H * W).permute(0, 2, 1)
#         _, (phase_h_n, _) = self.phase_lstm(phase_seq)
#         phase_lstm_out = phase_h_n[-1]
#         combined_features = torch.cat((md_lstm_out, phase_lstm_out), dim=1)
#         output = self.fusion_head(combined_features)
#         return output

# # ======================================================================================
# # STEP 3: 헬퍼 함수 정의
# # ======================================================================================

# def plot_confusion_matrix(cm, class_names, title='Overall Confusion Matrix'):
#     figure = plt.figure(figsize=(10, 10))
#     sns.heatmap(cm, annot=True, fmt="d", cmap=plt.cm.Blues, xticklabels=class_names, yticklabels=class_names)
#     plt.tight_layout()
#     plt.title(title)
#     plt.ylabel('True label')
#     plt.xlabel('Predicted label')
#     return figure

# def train_epoch(model, model_version, data_loader, criterion, optimizer, device):
#     model.train()
#     total_loss, total_correct, total_samples = 0, 0, 0
    
#     for data in tqdm(data_loader, desc="[Train]"):
#         if model_version in ['v1', 'v3']:
#             images, labels = data
#             images, labels = images.to(device), labels.to(device)
#             outputs = model(images)
#         elif model_version in ['v2', 'v4']:
#             md_images, phase_images, labels = data
#             md_images, phase_images, labels = md_images.to(device), phase_images.to(device), labels.to(device)
#             outputs = model(md_images, phase_images)

#         loss = criterion(outputs, labels)
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()

#         total_loss += loss.item()
#         _, preds = torch.max(outputs, 1)
#         total_correct += torch.sum(preds == labels.data)
#         total_samples += labels.size(0)

#     avg_loss = total_loss / len(data_loader)
#     avg_acc = total_correct.double() / total_samples
#     return avg_loss, avg_acc.item()

# def validate_epoch(model, model_version, data_loader, criterion, device):
#     model.eval()
#     total_loss, total_correct, total_samples = 0, 0, 0
#     all_preds, all_labels = [], []

#     with torch.no_grad():
#         for data in tqdm(data_loader, desc="[Validation]"):
#             if model_version in ['v1', 'v3']:
#                 images, labels = data
#                 images, labels = images.to(device), labels.to(device)
#                 outputs = model(images)
#             elif model_version in ['v2', 'v4']:
#                 md_images, phase_images, labels = data
#                 md_images, phase_images, labels = md_images.to(device), phase_images.to(device), labels.to(device)
#                 outputs = model(md_images, phase_images)

#             loss = criterion(outputs, labels)
#             total_loss += loss.item()
#             _, preds = torch.max(outputs, 1)
#             total_correct += torch.sum(preds == labels.data)
#             total_samples += labels.size(0)
#             all_preds.extend(preds.cpu().numpy())
#             all_labels.extend(labels.cpu().numpy())

#     avg_loss = total_loss / len(data_loader)
#     avg_acc = total_correct.double() / total_samples
#     return avg_loss, avg_acc.item(), all_preds, all_labels

# # ======================================================================================
# # STEP 4: 메인 실행 스크립트
# # ======================================================================================

# def main(args):
#     # --- 실험 설정 (딕셔너리) ---
#     experiment_configs = {
#         'v1': {'model': ModelV1_ResNet, 'dataset': DatasetMD, 'name': 'V1_ResNet_MD_Only'},
#         'v2': {'model': ModelV2_ResNetFusion, 'dataset': DatasetFusion, 'name': 'V2_ResNet_Fusion'},
#         'v3': {'model': ModelV3_ResNetLSTM, 'dataset': DatasetMD, 'name': 'V3_ResNet_LSTM_MD_Only'},
#         'v4': {'model': ModelV4_ResNetLSTMFusion, 'dataset': DatasetFusion, 'name': 'V4_Fusion_ResNet_LSTM'},
#     }
    
#     config = experiment_configs.get(args.model_version)
#     if not config:
#         raise ValueError(f"Invalid model version: {args.model_version}. Choose from {list(experiment_configs.keys())}")

#     DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#     print(f"Running Experiment: {config['name']} on {DEVICE}")
#     print(f"Hyperparameters: Batch={args.batch_size}, LR={args.lr}, Epochs={args.epochs}, Folds={args.k_folds}")

#     # --- 로그 디렉토리 설정 ---
#     log_dir_name = f"{config['name']}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
#     log_dir = os.path.join(args.log_base_dir, log_dir_name)
#     os.makedirs(log_dir, exist_ok=True)
    
#     # --- 데이터 변환 정의 ---
#     transform = transforms.Compose([
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#     ])

#     # --- 데이터셋 로드 ---
#     dataset_params = {'transform': transform}
#     if args.model_version in ['v1', 'v3']:
#         dataset_params['md_dir'] = args.md_dir
#     else: # v2, v4
#         if not args.phase_dir:
#             raise ValueError("Phase data directory (--phase_dir) is required for v2 and v4.")
#         dataset_params['md_dir'] = args.md_dir
#         dataset_params['phase_dir'] = args.phase_dir
        
#     full_dataset = config['dataset'](**dataset_params)
#     num_classes = len(full_dataset.class_to_idx)
#     class_names = list(full_dataset.class_to_idx.keys())

#     # --- K-Fold 교차 검증 ---
#     kfold = KFold(n_splits=args.k_folds, shuffle=True, random_state=53)
#     all_folds_preds, all_folds_labels = [], []
#     fold_results = [] # 각 fold의 최고 val_acc 저장

#     for fold, (train_ids, val_ids) in enumerate(kfold.split(full_dataset)):
#         print(f'{"="*25} FOLD {fold+1}/{args.k_folds} {"="*25}')
        
#         train_sampler = SubsetRandomSampler(train_ids)
#         val_sampler = SubsetRandomSampler(val_ids)
#         train_loader = DataLoader(full_dataset, batch_size=args.batch_size, sampler=train_sampler)
#         val_loader = DataLoader(full_dataset, batch_size=args.batch_size, sampler=val_sampler)

#         model = config['model'](num_classes=num_classes).to(DEVICE)
#         criterion = nn.CrossEntropyLoss()
#         optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        
#         # --- 조기 종료를 위한 변수 추가 ---
#         patience = 20  # 20 epoch 동안 성능 개선이 없으면 중단
#         patience_counter = 0
#         best_val_loss = float('inf')
#         best_val_acc = 0.0
#         # ------------------------------------
        
#         fold_writer = SummaryWriter(os.path.join(log_dir, f'fold_{fold+1}'))

#         for epoch in range(args.epochs):
#             train_loss, train_acc = train_epoch(model, args.model_version, train_loader, criterion, optimizer, DEVICE)
#             val_loss, val_acc, _, _ = validate_epoch(model, args.model_version, val_loader, criterion, DEVICE)
            
#             print(f"Epoch {epoch+1}/{args.epochs} -> Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
            
#             fold_writer.add_scalar('Loss/train', train_loss, epoch)
#             fold_writer.add_scalar('Accuracy/train', train_acc, epoch)
#             fold_writer.add_scalar('Loss/val', val_loss, epoch)
#             fold_writer.add_scalar('Accuracy/val', val_acc, epoch)
            
#             # --- 조기 종료 로직 ---
#             if val_loss < best_val_loss:
#                 best_val_loss = val_loss
#                 best_val_acc = val_acc # 최고 성능의 정확도도 함께 기록
#                 patience_counter = 0 # 성능이 개선되었으니 카운터 초기화
#                 # (Optional) Save best model for this fold
#                 torch.save(model.state_dict(), os.path.join(log_dir, f'fold_{fold+1}_best_model.pth'))
#             else:
#                 patience_counter += 1 # 성능 개선이 없으면 카운터 증가
            
#             if patience_counter >= patience:
#                 print(f"Early stopping at epoch {epoch+1}!")
#                 break # 학습 루프 탈출
#             # ------------------------

#         fold_writer.close()
#         fold_results.append(best_val_acc) # 해당 fold의 최고 성능을 저장

#         # 최고 성능 모델을 다시 로드하여 최종 예측값 수집
#         best_model_path = os.path.join(log_dir, f'fold_{fold+1}_best_model.pth')
#         if os.path.exists(best_model_path):
#             model.load_state_dict(torch.load(best_model_path))
        
#         _, _, fold_preds, fold_labels = validate_epoch(model, args.model_version, val_loader, criterion, DEVICE)
#         all_folds_preds.extend(fold_preds)
#         all_folds_labels.extend(fold_labels)

#     # --- 최종 결과 집계 및 로깅 ---
#     print(f'\n{"="*25} 최종 성능 평가 {"="*25}')
#     summary_writer = SummaryWriter(os.path.join(log_dir, 'summary'))
    
#     # K-Fold 결과 출력
#     mean_acc = np.mean(fold_results)
#     std_acc = np.std(fold_results)
#     print(f"Average Best Validation Accuracy across {args.k_folds} folds: {mean_acc:.4f} +/- {std_acc:.4f}")
    
#     # Confusion Matrix 및 Classification Report
#     cm = confusion_matrix(all_folds_labels, all_folds_preds)
#     cm_figure = plot_confusion_matrix(cm, class_names=class_names, title=f"Overall Confusion Matrix for {config['name']}")
#     summary_writer.add_figure('Overall_Performance/Confusion_Matrix', cm_figure, 0)
    
#     report_text = classification_report(all_folds_labels, all_folds_preds, target_names=class_names)
#     report_dict = classification_report(all_folds_labels, all_folds_preds, target_names=class_names, output_dict=True)
#     summary_writer.add_text('Overall_Performance/Classification_Report', f'<pre>{report_text}</pre>', 0)
#     print(report_text)

#     # HParams 로깅
#     summary_writer.add_hparams(
#         {'lr': args.lr, 'batch_size': args.batch_size, 'epochs': args.epochs, 'model': config['name']},
#         {'hparam/accuracy': report_dict['accuracy'], 'hparam/macro_f1': report_dict['macro avg']['f1-score'], 'hparam/kfold_avg_val_acc': mean_acc}
#     )
#     summary_writer.close()
#     print(f"\n모든 학습 및 평가 완료! TensorBoard 로그는 '{log_dir}' 폴더를 확인하세요.")


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description='Unified Training Script for 4 Model Versions.')
    
#     parser.add_argument('--model_version', type=str, required=True, choices=['v1', 'v2', 'v3', 'v4'],
#                         help='Model version to train (v1, v2, v3, or v4).')
#     parser.add_argument('--md_dir', type=str, required=True, help='Directory for Micro-Doppler data.')
#     parser.add_argument('--phase_dir', type=str, help='(Optional) Directory for Phase data, required for v2 and v4.')
#     parser.add_argument('--log_base_dir', type=str, default='runs', help='Base directory for saving TensorBoard logs.')
    
#     # Hyperparameters
#     parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training.')
#     parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate.')
#     parser.add_argument('--epochs', type=int, default=200, help='Maximum number of epochs to train.') # 200으로 수정
#     parser.add_argument('--k_folds', type=int, default=5, help='Number of folds for K-Fold cross-validation.')

#     args = parser.parse_args()
#     main(args)


import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
import os
from PIL import Image
import numpy as np
from tqdm import tqdm
import datetime
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import argparse
import random

# ======================================================================================
# STEP 1: 데이터셋 클래스 정의 (2종류)
# ======================================================================================

# Version 1, 3 용 데이터셋 (MD Only)
class DatasetMD(Dataset):
    """Micro-Doppler 이미지만 로드하는 데이터셋"""
    def __init__(self, md_dir, transform=None):
        self.md_dir = md_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        class_names = sorted(os.listdir(md_dir))
        for i, class_name in enumerate(class_names):
            self.class_to_idx[class_name] = i
            self.idx_to_class[i] = class_name
            md_class_path = os.path.join(md_dir, class_name)
            for img_name in sorted(os.listdir(md_class_path)):
                md_img_path = os.path.join(md_class_path, img_name)
                self.samples.append((md_img_path, i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        md_img_path, label = self.samples[idx]
        md_image = Image.open(md_img_path).convert("RGB")
        if self.transform:
            md_image = self.transform(md_image)
        return md_image, label

# Version 2, 4 용 데이터셋 (MD + Phase Fusion)
class DatasetFusion(Dataset):
    """Micro-Doppler와 Phase 이미지를 함께 로드하는 데이터셋"""
    def __init__(self, md_dir, phase_dir, transform=None):
        self.md_dir = md_dir
        self.phase_dir = phase_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        class_names = sorted(os.listdir(md_dir))
        for i, class_name in enumerate(class_names):
            self.class_to_idx[class_name] = i
            self.idx_to_class[i] = class_name
            md_class_path = os.path.join(md_dir, class_name)
            phase_class_path = os.path.join(phase_dir, class_name)
            for img_name in sorted(os.listdir(md_class_path)):
                md_img_path = os.path.join(md_class_path, img_name)
                phase_img_path = os.path.join(phase_class_path, img_name)
                if os.path.exists(phase_img_path):
                    self.samples.append((md_img_path, phase_img_path, i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        md_img_path, phase_img_path, label = self.samples[idx]
        md_image = Image.open(md_img_path).convert("RGB")
        phase_image = Image.open(phase_img_path).convert("RGB")
        if self.transform:
            md_image = self.transform(md_image)
            phase_image = self.transform(phase_image)
        return md_image, phase_image, label

# ======================================================================================
# STEP 2: 모델 아키텍처 정의 (4종류)
# ======================================================================================

# Version 1: ResNet (MD Only)
def ModelV1_ResNet(num_classes):
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

# Version 2: Two-Branch ResNet (Fusion)
class ModelV2_ResNetFusion(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.md_branch = resnet18(weights=ResNet18_Weights.DEFAULT)
        md_in_features = self.md_branch.fc.in_features
        self.md_branch.fc = nn.Identity()
        self.phase_branch = resnet18(weights=ResNet18_Weights.DEFAULT)
        phase_in_features = self.phase_branch.fc.in_features
        self.phase_branch.fc = nn.Identity()
        self.fusion_head = nn.Sequential(
            nn.Linear(md_in_features + phase_in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    def forward(self, md_image, phase_image):
        md_features = self.md_branch(md_image)
        phase_features = self.phase_branch(phase_image)
        combined_features = torch.cat((md_features, phase_features), dim=1)
        output = self.fusion_head(combined_features)
        return output

# Version 3: ResNet + LSTM (MD Only)
class ModelV3_ResNetLSTM(nn.Module):
    def __init__(self, num_classes, lstm_hidden_size=256, lstm_layers=2):
        super().__init__()
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.lstm = nn.LSTM(
            input_size=512, hidden_size=lstm_hidden_size,
            num_layers=lstm_layers, batch_first=True
        )
        self.fc = nn.Linear(lstm_hidden_size, num_classes)
    def forward(self, x):
        features = self.backbone(x)
        B, C, H, W = features.size()
        features_seq = features.view(B, C, H * W).permute(0, 2, 1)
        _, (h_n, _) = self.lstm(features_seq)
        last_hidden_state = h_n[-1]
        output = self.fc(last_hidden_state)
        return output

# Version 4: Two-Branch ResNet + LSTM (Fusion)
class ModelV4_ResNetLSTMFusion(nn.Module):
    def __init__(self, num_classes, lstm_hidden_size=256, lstm_layers=2):
        super().__init__()
        md_resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.md_backbone = nn.Sequential(*list(md_resnet.children())[:-2])
        self.md_lstm = nn.LSTM(input_size=512, hidden_size=lstm_hidden_size, num_layers=lstm_layers, batch_first=True)
        phase_resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.phase_backbone = nn.Sequential(*list(phase_resnet.children())[:-2])
        self.phase_lstm = nn.LSTM(input_size=512, hidden_size=lstm_hidden_size, num_layers=lstm_layers, batch_first=True)
        self.fusion_head = nn.Sequential(
            nn.Linear(lstm_hidden_size * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    def forward(self, md_image, phase_image):
        md_features = self.md_backbone(md_image)
        B, C, H, W = md_features.size()
        md_seq = md_features.view(B, C, H * W).permute(0, 2, 1)
        _, (md_h_n, _) = self.md_lstm(md_seq)
        md_lstm_out = md_h_n[-1]
        phase_features = self.phase_backbone(phase_image)
        B, C, H, W = phase_features.size()
        phase_seq = phase_features.view(B, C, H * W).permute(0, 2, 1)
        _, (phase_h_n, _) = self.phase_lstm(phase_seq)
        phase_lstm_out = phase_h_n[-1]
        combined_features = torch.cat((md_lstm_out, phase_lstm_out), dim=1)
        output = self.fusion_head(combined_features)
        return output

# ======================================================================================
# STEP 3: 헬퍼 함수 정의
# ======================================================================================

def plot_confusion_matrix(cm, class_names, title='Overall Confusion Matrix'):
    figure = plt.figure(figsize=(10, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap=plt.cm.Blues, xticklabels=class_names, yticklabels=class_names)
    plt.tight_layout()
    plt.title(title)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    return figure

def train_epoch(model, model_version, data_loader, criterion, optimizer, device):
    model.train()
    total_loss, total_correct, total_samples = 0, 0, 0
    
    for data in tqdm(data_loader, desc="[Train]"):
        if model_version in ['v1', 'v3']:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
        elif model_version in ['v2', 'v4']:
            md_images, phase_images, labels = data
            md_images, phase_images, labels = md_images.to(device), phase_images.to(device), labels.to(device)
            outputs = model(md_images, phase_images)

        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        total_correct += torch.sum(preds == labels.data)
        total_samples += labels.size(0)

    avg_loss = total_loss / len(data_loader)
    avg_acc = total_correct.double() / total_samples
    return avg_loss, avg_acc.item()

def validate_epoch(model, model_version, data_loader, criterion, device):
    model.eval()
    total_loss, total_correct, total_samples = 0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for data in tqdm(data_loader, desc="[Validation]"):
            if model_version in ['v1', 'v3']:
                images, labels = data
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
            elif model_version in ['v2', 'v4']:
                md_images, phase_images, labels = data
                md_images, phase_images, labels = md_images.to(device), phase_images.to(device), labels.to(device)
                outputs = model(md_images, phase_images)

            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            total_correct += torch.sum(preds == labels.data)
            total_samples += labels.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(data_loader)
    avg_acc = total_correct.double() / total_samples
    return avg_loss, avg_acc.item(), all_preds, all_labels

# ======================================================================================
# STEP 4: 메인 실행 스크립트 (수정됨)
# ======================================================================================

def set_seed(seed):
    """실험의 재현성을 위해 모든 랜덤 시드를 고정하는 함수"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def run_single_experiment(args, seed):
    """
    단일 시드에 대한 전체 K-Fold 교차 검증 실험을 실행하고 결과를 반환합니다.
    """
    set_seed(seed)
    
    experiment_configs = {
        'v1': {'model': ModelV1_ResNet, 'dataset': DatasetMD, 'name': 'V1_ResNet_MD_Only'},
        'v2': {'model': ModelV2_ResNetFusion, 'dataset': DatasetFusion, 'name': 'V2_ResNet_Fusion'},
        'v3': {'model': ModelV3_ResNetLSTM, 'dataset': DatasetMD, 'name': 'V3_ResNet_LSTM_MD_Only'},
        'v4': {'model': ModelV4_ResNetLSTMFusion, 'dataset': DatasetFusion, 'name': 'V4_Fusion_ResNet_LSTM'},
    }
    
    config = experiment_configs.get(args.model_version)
    if not config:
        raise ValueError(f"Invalid model version: {args.model_version}. Choose from {list(experiment_configs.keys())}")

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running {config['name']} with Seed {seed} on {DEVICE}")

    log_dir_name = f"{config['name']}_seed_{seed}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    log_dir = os.path.join(args.log_base_dir, log_dir_name)
    os.makedirs(log_dir, exist_ok=True)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset_params = {'transform': transform}
    if args.model_version in ['v1', 'v3']:
        dataset_params['md_dir'] = args.md_dir
    else:
        if not args.phase_dir:
            raise ValueError("Phase data directory (--phase_dir) is required for v2 and v4.")
        dataset_params['md_dir'] = args.md_dir
        dataset_params['phase_dir'] = args.phase_dir
        
    full_dataset = config['dataset'](**dataset_params)
    num_classes = len(full_dataset.class_to_idx)
    class_names = list(full_dataset.class_to_idx.keys())

    kfold = KFold(n_splits=args.k_folds, shuffle=True, random_state=seed)
    all_folds_preds, all_folds_labels = [], []
    fold_results = []

    for fold, (train_ids, val_ids) in enumerate(kfold.split(full_dataset)):
        print(f'{"="*25} FOLD {fold+1}/{args.k_folds} {"="*25}')
        
        train_sampler = SubsetRandomSampler(train_ids)
        val_sampler = SubsetRandomSampler(val_ids)
        train_loader = DataLoader(full_dataset, batch_size=args.batch_size, sampler=train_sampler)
        val_loader = DataLoader(full_dataset, batch_size=args.batch_size, sampler=val_sampler)

        model = config['model'](num_classes=num_classes).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        
        patience = 20
        patience_counter = 0
        best_val_loss = float('inf')
        best_val_acc = 0.0
        
        fold_writer = SummaryWriter(os.path.join(log_dir, f'fold_{fold+1}'))

        for epoch in range(args.epochs):
            train_loss, train_acc = train_epoch(model, args.model_version, train_loader, criterion, optimizer, DEVICE)
            val_loss, val_acc, _, _ = validate_epoch(model, args.model_version, val_loader, criterion, DEVICE)
            
            fold_writer.add_scalar('Loss/train', train_loss, epoch)
            fold_writer.add_scalar('Accuracy/train', train_acc, epoch)
            fold_writer.add_scalar('Loss/val', val_loss, epoch)
            fold_writer.add_scalar('Accuracy/val', val_acc, epoch)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(log_dir, f'fold_{fold+1}_best_model.pth'))
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                break
        
        fold_writer.close()
        fold_results.append(best_val_acc)

        best_model_path = os.path.join(log_dir, f'fold_{fold+1}_best_model.pth')
        if os.path.exists(best_model_path):
            model.load_state_dict(torch.load(best_model_path))
        
        _, _, fold_preds, fold_labels = validate_epoch(model, args.model_version, val_loader, criterion, DEVICE)
        all_folds_preds.extend(fold_preds)
        all_folds_labels.extend(fold_labels)

    cm = confusion_matrix(all_folds_labels, all_folds_preds)
    report_dict = classification_report(all_folds_labels, all_folds_preds, target_names=class_names, output_dict=True)
    
    return {
        'preds': all_folds_preds,
        'labels': all_folds_labels,
        'accuracy': report_dict['accuracy'],
        'macro_f1': report_dict['macro avg']['f1-score'],
        'kfold_avg_val_acc': np.mean(fold_results)
    }

def main(args):
    """
    여러 시드로 실험을 반복하고 결과를 취합하여 최종 성능을 분석합니다.
    """
    # 여러 실험에 사용할 시드 리스트
    seeds = [42, 53, 64, 75, 86]
    
    # 각 시드별 결과를 저장할 리스트
    all_results = []
    
    for seed in seeds:
        # 각 시드별로 단일 실험을 실행하고 결과를 저장
        results = run_single_experiment(args, seed)
        all_results.append(results)

    # ----------------------------------------------------------------------
    # 모든 실험 결과 취합 및 최종 분석
    # ----------------------------------------------------------------------
    
    # 모든 실험의 예측값과 실제 라벨을 하나로 합침
    all_preds_agg = [p for r in all_results for p in r['preds']]
    all_labels_agg = [l for r in all_results for l in r['labels']]
    
    # 각 지표의 평균과 표준 편차를 계산
    acc_scores = [r['accuracy'] for r in all_results]
    macro_f1_scores = [r['macro_f1'] for r in all_results]
    kfold_avg_acc_scores = [r['kfold_avg_val_acc'] for r in all_results]
    
    mean_acc = np.mean(acc_scores)
    std_acc = np.std(acc_scores)
    mean_macro_f1 = np.mean(macro_f1_scores)
    std_macro_f1 = np.std(macro_f1_scores)
    mean_kfold_acc = np.mean(kfold_avg_acc_scores)
    std_kfold_acc = np.std(kfold_avg_acc_scores)

    # 최종 결과 로깅
    final_log_dir = os.path.join(args.log_base_dir, f'OVERALL_SUMMARY_{datetime.datetime.now().strftime("%Y%m%d-%H%M%S")}')
    summary_writer = SummaryWriter(final_log_dir)
    
    print(f'\n{"="*25} 최종 집계 결과 {"="*25}')
    print(f"Accuracy across {len(seeds)} seeds: {mean_acc:.4f} +/- {std_acc:.4f}")
    print(f"Macro F1-Score across {len(seeds)} seeds: {mean_macro_f1:.4f} +/- {std_macro_f1:.4f}")
    print(f"K-Fold Avg Val Acc across {len(seeds)} seeds: {mean_kfold_acc:.4f} +/- {std_kfold_acc:.4f}")

    # 종합 Confusion Matrix 생성 및 로깅
    # 클래스 이름을 다시 가져와야 함 (이 부분은 DatasetMD나 DatasetFusion에서 가져올 수 있음)
    temp_dataset = DatasetMD(args.md_dir)
    class_names = list(temp_dataset.class_to_idx.keys())
    cm = confusion_matrix(all_labels_agg, all_preds_agg)
    cm_figure = plot_confusion_matrix(cm, class_names=class_names, title=f"Overall Confusion Matrix (Aggregated over {len(seeds)} seeds)")
    summary_writer.add_figure('Overall_Performance/Aggregated_Confusion_Matrix', cm_figure, 0)
    
    # 종합 Classification Report 생성 및 로깅
    report_text = classification_report(all_labels_agg, all_preds_agg, target_names=class_names)
    summary_writer.add_text('Overall_Performance/Aggregated_Classification_Report', f'<pre>{report_text}</pre>', 0)
    print(report_text)
    
    # HParams 로깅 (평균 및 표준편차)
    summary_writer.add_hparams(
        {'lr': args.lr, 'batch_size': args.batch_size, 'epochs': args.epochs, 'model': args.model_version, 'seeds': len(seeds)},
        {'hparam/avg_accuracy': mean_acc, 'hparam/avg_macro_f1': mean_macro_f1, 'hparam/avg_kfold_val_acc': mean_kfold_acc}
    )
    summary_writer.close()
    print(f"\n모든 실험 및 집계 완료! 최종 TensorBoard 로그는 '{final_log_dir}' 폴더를 확인하세요.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Unified Training Script for 4 Model Versions.')
    
    parser.add_argument('--model_version', type=str, required=True, choices=['v1', 'v2', 'v3', 'v4'],
                        help='Model version to train (v1, v2, v3, or v4).')
    parser.add_argument('--md_dir', type=str, required=True, help='Directory for Micro-Doppler data.')
    parser.add_argument('--phase_dir', type=str, help='(Optional) Directory for Phase data, required for v2 and v4.')
    parser.add_argument('--log_base_dir', type=str, default='runs', help='Base directory for saving TensorBoard logs.')
    
    # Hyperparameters
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training.')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate.')
    parser.add_argument('--epochs', type=int, default=200, help='Maximum number of epochs to train.')
    parser.add_argument('--k_folds', type=int, default=5, help='Number of folds for K-Fold cross-validation.')

    args = parser.parse_args()
    main(args)