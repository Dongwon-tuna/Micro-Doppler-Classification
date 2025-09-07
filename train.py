import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

import os
from PIL import Image
import numpy as np
from tqdm import tqdm # 학습 진행률 표시


class MicroDopplerDataset(Dataset):
    def __init__(self, md_dir, phase_dir, transform=None):
        self.md_dir = md_dir
        self.phase_dir = phase_dir
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}
        self.idx_to_class = {}

        # 클래스 이름과 인덱스 매핑
        class_names = sorted(os.listdir(md_dir))
        for i, class_name in enumerate(class_names):
            self.class_to_idx[class_name] = i
            self.idx_to_class[i] = class_name
            
            md_class_path = os.path.join(md_dir, class_name)
            phase_class_path = os.path.join(phase_dir, class_name)
            
            # 파일 이름이 같다고 가정하고 쌍을 만듭니다.
            for img_name in sorted(os.listdir(md_class_path)):
                md_img_path = os.path.join(md_class_path, img_name)
                phase_img_path = os.path.join(phase_class_path, img_name)
                
                if os.path.exists(phase_img_path):
                    self.samples.append((md_img_path, phase_img_path, i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        md_img_path, phase_img_path, label = self.samples[idx]
        
        # RGB로 변환하여 채널 수를 3으로 맞춤
        md_image = Image.open(md_img_path).convert("RGB")
        phase_image = Image.open(phase_img_path).convert("RGB")
        
        if self.transform:
            md_image = self.transform(md_image)
            phase_image = self.transform(phase_image)
            
        return md_image, phase_image, label

# 이미지 변환 정의 (ResNet의 사전학습된 가중치에 맞춰 정규화)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class TwoBranchResNet(nn.Module):
    def __init__(self, num_classes):
        super(TwoBranchResNet, self).__init__()
        
        # 1. MD 이미지용 ResNet 브랜치
        self.md_branch = resnet18(weights=ResNet18_Weights.DEFAULT)
        # 마지막 레이어를 특징 추출기(512 차원)로 교체
        md_in_features = self.md_branch.fc.in_features
        self.md_branch.fc = nn.Identity()

        # 2. Phase 이미지용 ResNet 브랜치
        self.phase_branch = resnet18(weights=ResNet18_Weights.DEFAULT)
        phase_in_features = self.phase_branch.fc.in_features
        self.phase_branch.fc = nn.Identity()

        # 3. 두 특징을 결합하여 분류하는 Fusion Head
        # (512 + 512 = 1024 차원 입력)
        self.fusion_head = nn.Sequential(
            nn.Linear(md_in_features + phase_in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, md_image, phase_image):
        # 각 브랜치에서 특징 추출
        md_features = self.md_branch(md_image)
        phase_features = self.phase_branch(phase_image)
        
        # 특징 결합
        combined_features = torch.cat((md_features, phase_features), dim=1)
        
        # 최종 분류
        output = self.fusion_head(combined_features)
        return output
    

    # --- 하이퍼파라미터 설정 ---
MD_DATA_DIR = "md_data"
PHASE_DATA_DIR = "phase_data"
BATCH_SIZE = 16
LEARNING_RATE = 1e-4
EPOCHS = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# --- 데이터 준비 ---
full_dataset = MicroDopplerDataset(md_dir=MD_DATA_DIR, phase_dir=PHASE_DATA_DIR, transform=transform)
num_classes = len(full_dataset.class_to_idx)

# 데이터셋을 train, validation으로 분리 (80:20)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# --- 모델, 손실함수, 옵티마이저 정의 ---
model = TwoBranchResNet(num_classes=num_classes).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --- 학습 시작 ---
for epoch in range(EPOCHS):
    # Training
    model.train()
    train_loss, train_correct = 0, 0
    for md_images, phase_images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]"):
        md_images, phase_images, labels = md_images.to(DEVICE), phase_images.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(md_images, phase_images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        train_correct += torch.sum(preds == labels.data)

    # Validation
    model.eval()
    val_loss, val_correct = 0, 0
    with torch.no_grad():
        for md_images, phase_images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]"):
            md_images, phase_images, labels = md_images.to(DEVICE), phase_images.to(DEVICE), labels.to(DEVICE)
            outputs = model(md_images, phase_images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            val_correct += torch.sum(preds == labels.data)
            
    # 에폭 결과 출력
    avg_train_loss = train_loss / len(train_loader)
    train_acc = train_correct.double() / len(train_dataset)
    avg_val_loss = val_loss / len(val_loader)
    val_acc = val_correct.double() / len(val_dataset)
    
    print(f"\nEpoch {epoch+1}/{EPOCHS} -> "
          f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.4f} | "
          f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.4f}\n")

print("학습 완료!")

# 학습된 모델 저장 (선택)
# torch.save(model.state_dict(), "two_branch_model.pth")