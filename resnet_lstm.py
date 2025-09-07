# 파일 이름: train_fusion_resnet_lstm.py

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
import argparse ## << 추가된 부분: argparse 라이브러리 import

# --- STEP 1: 커스텀 데이터셋 클래스 (MD와 Phase 모두 사용) ---
# (이 부분은 변경사항이 없습니다)
class MicroDopplerDataset(Dataset):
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

# --- STEP 2: Two-Branch ResNet+LSTM 모델 아키텍처 ---
# (이 부분은 변경사항이 없습니다)
class TwoBranchResNetLSTM(nn.Module):
    def __init__(self, num_classes, lstm_hidden_size=256, lstm_layers=2):
        super(TwoBranchResNetLSTM, self).__init__()
        
        # --- MD 브랜치 ---
        md_resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.md_backbone = nn.Sequential(*list(md_resnet.children())[:-2])
        self.md_lstm = nn.LSTM(input_size=512, hidden_size=lstm_hidden_size, num_layers=lstm_layers, batch_first=True)

        # --- Phase 브랜치 ---
        phase_resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.phase_backbone = nn.Sequential(*list(phase_resnet.children())[:-2])
        self.phase_lstm = nn.LSTM(input_size=512, hidden_size=lstm_hidden_size, num_layers=lstm_layers, batch_first=True)

        # --- Fusion Head ---
        self.fusion_head = nn.Sequential(
            nn.Linear(lstm_hidden_size * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, md_image, phase_image):
        # --- MD 브랜치 Forward ---
        md_features = self.md_backbone(md_image)
        B, C, H, W = md_features.size()
        md_seq = md_features.view(B, C, H * W).permute(0, 2, 1)
        _, (md_h_n, _) = self.md_lstm(md_seq)
        md_lstm_out = md_h_n[-1] 

        # --- Phase 브랜치 Forward ---
        phase_features = self.phase_backbone(phase_image)
        B, C, H, W = phase_features.size()
        phase_seq = phase_features.view(B, C, H * W).permute(0, 2, 1)
        _, (phase_h_n, _) = self.phase_lstm(phase_seq)
        phase_lstm_out = phase_h_n[-1]

        # --- 특징 결합 및 최종 분류 ---
        combined_features = torch.cat((md_lstm_out, phase_lstm_out), dim=1)
        output = self.fusion_head(combined_features)
        return output

# --- STEP 3: Confusion Matrix 헬퍼 함수 ---
# (이 부분은 변경사항이 없습니다)
def plot_confusion_matrix(cm, class_names):
    figure = plt.figure(figsize=(10, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap=plt.cm.Blues, xticklabels=class_names, yticklabels=class_names)
    plt.tight_layout()
    plt.title('Overall Confusion Matrix')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    return figure

# --- STEP 4: 메인 학습/평가 스크립트 ---
def main():
    ## << 추가된 부분: 터미널 인자를 받기 위한 argparse 설정 ---
    parser = argparse.ArgumentParser(description='Train a Two-Branch ResNet+LSTM Fusion model.')
    parser.add_argument('--md_dir', type=str, default='md_data', help='Directory for Micro-Doppler data')
    parser.add_argument('--phase_dir', type=str, default='phase_data', help='Directory for Phase data')
    args = parser.parse_args()

    ## << 수정된 부분: 하드코딩된 경로를 argparse 인자로 대체
    MD_DATA_DIR = args.md_dir
    PHASE_DATA_DIR = args.phase_dir
    
    BATCH_SIZE, LEARNING_RATE, EPOCHS, K_FOLDS = 16, 1e-4, 150, 5
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Using device: {DEVICE}")
    print(f"Using Micro-Doppler data from: '{MD_DATA_DIR}'")
    print(f"Using Phase data from: '{PHASE_DATA_DIR}'")

    log_dir = os.path.join("data", f"V4_Fusion_ResNet_LSTM_{os.path.basename(MD_DATA_DIR)}_{os.path.basename(PHASE_DATA_DIR)}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    full_dataset = MicroDopplerDataset(md_dir=MD_DATA_DIR, phase_dir=PHASE_DATA_DIR, transform=transform)
    num_classes = len(full_dataset.class_to_idx)
    class_names = list(full_dataset.class_to_idx.keys())
    
    kfold = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    
    # 모든 fold의 결과를 저장하기 위한 리스트 초기화
    all_folds_preds, all_folds_labels = [], []
    all_folds_train_losses, all_folds_val_losses = [], []
    all_folds_train_accs, all_folds_val_accs = [], []


    for fold, (train_ids, val_ids) in enumerate(kfold.split(full_dataset)):
        print(f'{"="*25} FOLD {fold+1}/{K_FOLDS} {"="*25}')
        
        # 각 fold의 결과를 임시로 저장할 리스트를 생성합니다.
        fold_train_losses, fold_val_losses = [], []
        fold_train_accs, fold_val_accs = [], []

        train_sampler = SubsetRandomSampler(train_ids)
        val_sampler = SubsetRandomSampler(val_ids)
        train_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, sampler=train_sampler)
        val_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, sampler=val_sampler)

        model = TwoBranchResNetLSTM(num_classes=num_classes).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        for epoch in range(EPOCHS):
            model.train()
            train_loss, train_correct = 0, 0
            for md_images, phase_images, labels in tqdm(train_loader, desc=f"Fold {fold+1} Epoch {epoch+1} [Train]"):
                md_images, phase_images, labels = md_images.to(DEVICE), phase_images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(md_images, phase_images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                train_correct += torch.sum(preds == labels.data)
            
            model.eval()
            val_loss, val_correct = 0, 0
            with torch.no_grad():
                for md_images, phase_images, labels in val_loader:
                    md_images, phase_images, labels = md_images.to(DEVICE), phase_images.to(DEVICE), labels.to(DEVICE)
                    outputs = model(md_images, phase_images)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    _, preds = torch.max(outputs, 1)
                    val_correct += torch.sum(preds == labels.data)

            # epoch 결과를 임시 리스트에 추가합니다.
            epoch_train_loss = train_loss / len(train_loader)
            epoch_train_acc = train_correct.double() / len(train_ids)
            epoch_val_loss = val_loss / len(val_loader)
            epoch_val_acc = val_correct.double() / len(val_ids)

            fold_train_losses.append(epoch_train_loss)
            fold_train_accs.append(epoch_train_acc.item())
            fold_val_losses.append(epoch_val_loss)
            fold_val_accs.append(epoch_val_acc.item())
            
            print(f"Epoch {epoch+1}/{EPOCHS} -> Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.4f} | Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.4f}")

        # 현재 fold의 학습이 끝나면, 전체 결과 리스트에 현재 fold의 결과 리스트를 추가합니다.
        all_folds_train_losses.append(fold_train_losses)
        all_folds_train_accs.append(fold_train_accs)
        all_folds_val_losses.append(fold_val_losses)
        all_folds_val_accs.append(fold_val_accs)

        # 최종 예측값과 레이블 수집
        model.eval()
        with torch.no_grad():
            for md_images, phase_images, labels in val_loader:
                md_images, phase_images, labels = md_images.to(DEVICE), phase_images.to(DEVICE), labels.to(DEVICE)
                outputs = model(md_images, phase_images)
                _, preds = torch.max(outputs, 1)
                all_folds_preds.extend(preds.cpu().numpy())
                all_folds_labels.extend(labels.cpu().numpy())
        
        print(f"Fold {fold+1} 학습 완료.\n")
    
    # 모든 fold 학습 종료 후, 평균 성능 곡선을 TensorBoard에 기록
    print(f'{"="*20} 평균 성능 곡선 기록 중... {"="*20}')
    avg_writer = SummaryWriter(os.path.join(log_dir, 'average_curves'))
    
    avg_train_loss = np.mean(np.array(all_folds_train_losses), axis=0)
    avg_train_acc = np.mean(np.array(all_folds_train_accs), axis=0)
    avg_val_loss = np.mean(np.array(all_folds_val_losses), axis=0)
    avg_val_acc = np.mean(np.array(all_folds_val_accs), axis=0)

    for epoch in range(EPOCHS):
        avg_writer.add_scalar('Loss/train_avg', avg_train_loss[epoch], epoch)
        avg_writer.add_scalar('Accuracy/train_avg', avg_train_acc[epoch], epoch)
        avg_writer.add_scalar('Loss/val_avg', avg_val_loss[epoch], epoch)
        avg_writer.add_scalar('Accuracy/val_avg', avg_val_acc[epoch], epoch)
    
    avg_writer.close()
    print("평균 성능 곡선 기록 완료.")
        
    print(f'\n{"="*20} 최종 성능 평가 {"="*20}')
    summary_writer = SummaryWriter(os.path.join(log_dir, 'summary'))
    cm = confusion_matrix(all_folds_labels, all_folds_preds)
    cm_figure = plot_confusion_matrix(cm, class_names=class_names)
    summary_writer.add_figure('Overall_Performance/Confusion_Matrix', cm_figure, 0)
    
    report = classification_report(all_folds_labels, all_folds_preds, target_names=class_names, output_dict=False)
    report_dict = classification_report(all_folds_labels, all_folds_preds, target_names=class_names, output_dict=True)
    summary_writer.add_text('Overall_Performance/Classification_Report', f'<pre>{report}</pre>', 0)
    print(report)

    avg_accuracy = report_dict['accuracy']
    avg_macro_f1 = report_dict['macro avg']['f1-score']
    summary_writer.add_hparams(
        {'lr': LEARNING_RATE, 'batch_size': BATCH_SIZE, 'epochs': EPOCHS, 'model': 'Fusion_ResNet_LSTM'},
        {'hparam/accuracy': avg_accuracy, 'hparam/macro_f1': avg_macro_f1}
    )
    summary_writer.close()
    print(f"\n모든 학습 및 평가 완료! TensorBoard 로그는 '{log_dir}' 폴더를 확인하세요.")

if __name__ == "__main__":
    main()