import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import preprocessing

# 파일 로드
filename = "moving_target_dataset.npy"
signatures = np.load(filename, allow_pickle=True)

# 클래스 이름 추출
class_names = []
for signature in signatures:
    if not any(signature['class_name'] in s for s in class_names):
        class_names.append(signature['class_name'])

print("Class names:", class_names)

# 클래스별 signature 하나씩 시각화
is_shown = {class_name: False for class_name in class_names}

for signature in signatures:
    class_name = signature['class_name']
    snr_len = len(signature['snr_db'])

    if (snr_len > 500) or (class_name == "uav" and snr_len > 100):
        if not is_shown[class_name]:
            is_shown[class_name] = True

            arr = signature['signature']
            arr = 20 * np.log10(np.abs(arr)).T  # transpose

            prf = signature['radar_parameters']['prf']

            plt.imshow(arr, cmap='jet', aspect='auto',
                       vmax=np.max(arr) - 20,
                       vmin=np.max(arr) - 70,
                       extent=[0, arr.shape[1], -int(prf/2), int(prf/2)])
            plt.title(class_name)
            plt.xlabel('Time (samples)')
            plt.ylabel('Doppler frequency shift (Hz)')
            plt.colorbar(label='Amplitude (dB)')
            plt.tight_layout()
            plt.show()

# Train/test split
all_indices = list(range(len(signatures)))
train_indices, test_indices = train_test_split(all_indices, test_size=0.2, random_state=42)

train_signatures = [signatures[i] for i in train_indices]
test_signatures = [signatures[i] for i in test_indices]

# 라벨 인코딩
le = preprocessing.LabelEncoder()
le.fit(class_names)

# 샘플 수 카운트
n_samples_train = sum(len(s['ts']) for s in train_signatures)
n_samples_test = sum(len(s['ts']) for s in test_signatures)

print("Train dataset size:", n_samples_train)
print("Test dataset size:", n_samples_test)
