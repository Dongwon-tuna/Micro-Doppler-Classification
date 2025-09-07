import numpy as np
import os
from collections import defaultdict
import cv2

# =============================================================================
# STEP 0: 리사이즈 헬퍼 함수 정의 (변경 없음)
# =============================================================================
def resize_with_padding(image, target_size=(224, 224)):
    # ... (이전 코드와 동일)
    h, w = image.shape[:2]
    c = image.shape[2] if len(image.shape) == 3 else 1
    target_w, target_h = target_size
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if c == 1:
        padded_image = np.full((target_h, target_w), 0, dtype=np.uint8)
    else:
        padded_image = np.full((target_h, target_w, c), 0, dtype=np.uint8)
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    if c == 1:
        padded_image[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized_image
    else:
        padded_image[y_offset:y_offset + new_h, x_offset:x_offset + new_w, :] = resized_image
    return padded_image

# --- NEW ---: 2D 배열을 0-255 범위의 이미지 채널로 정규화하는 함수
def normalize_channel(channel_data):
    # NaN이나 Inf 값을 0으로 처리
    channel_data[~np.isfinite(channel_data)] = 0
    # 0-1 범위로 정규화
    min_val, max_val = np.min(channel_data), np.max(channel_data)
    if max_val - min_val > 0:
        channel_data = (channel_data - min_val) / (max_val - min_val)
    # 0-255 범위의 uint8로 변환
    return (channel_data * 255).astype(np.uint8)

# =============================================================================
# STEP 1: 파일 로드 및 설정
# =============================================================================
filename = "moving_target_dataset.npy"
signatures = np.load(filename, allow_pickle=True)

output_dir = "feature_summary_images_224x224"
os.makedirs(output_dir, exist_ok=True)
class_counts = defaultdict(int)

print(f"총 {len(signatures)}개의 시그니처에서 특징 요약 이미지 생성을 시작합니다...")

# =============================================================================
# STEP 2: 각 시그니처를 순회하며 특징 요약 이미지 생성 및 저장
# =============================================================================
for i, signature in enumerate(signatures):
    complex_arr = signature['signature']
    class_name = signature['class_name']
    
    class_dir = os.path.join(output_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    class_counts[class_name] += 1
    img_filename = f"{class_counts[class_name]:04d}.png"
    img_path = os.path.join(class_dir, img_filename)

    # --- ★★★ 핵심 로직: 3가지 물리적 특징을 계산하여 RGB 채널로 사용 ★★★ ---
    
    # 1. 크기(Magnitude) 계산 -> R 채널
    magnitude = 20 * np.log10(np.abs(complex_arr.T) + 1e-9)
    
    # 2. 펼쳐진 위상(Unwrapped Phase) 계산 -> G 채널
    phase = np.unwrap(np.angle(complex_arr.T), axis=0)

    # 3. 순간 주파수(Instantaneous Frequency) 계산 -> B 채널
    # 위상을 시간(axis=0)에 대해 미분(차분)하여 계산
    inst_freq = np.diff(phase, axis=0, append=phase[-1:, :])

    # 4. 각 채널을 0-255 범위의 이미지로 정규화
    r_channel = normalize_channel(magnitude)
    g_channel = normalize_channel(phase)
    b_channel = normalize_channel(inst_freq)

    # 5. 3개의 채널을 하나의 RGB 이미지로 결합
    feature_image = np.stack([r_channel, g_channel, b_channel], axis=-1)

    # 6. 최종 리사이즈 및 저장
    final_image = resize_with_padding(feature_image, target_size=(224, 224))
    # OpenCV는 BGR 순서로 저장하므로, RGB -> BGR 변환 후 저장
    final_image_bgr = cv2.cvtColor(final_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(img_path, final_image_bgr)

print(f"\n✅ 특징 요약 이미지 저장 완료! → {os.path.abspath(output_dir)}")