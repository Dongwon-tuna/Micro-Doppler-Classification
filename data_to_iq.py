import numpy as np
import os
from collections import defaultdict
import cv2

# =============================================================================
# STEP 0: 리사이즈 헬퍼 함수 정의
# =============================================================================
def resize_with_padding(image, target_size=(224, 224)):
    h, w = image.shape[:2]
    c = image.shape[2] if len(image.shape) == 3 else 1
    target_w, target_h = target_size
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    
    # ★★★ 여기를 수정했습니다 ★★★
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

# =============================================================================
# STEP 1: 파일 로드 및 설정
# =============================================================================
filename = "moving_target_dataset.npy"
signatures = np.load(filename, allow_pickle=True)

output_dir = "iq_images_224x224"
os.makedirs(output_dir, exist_ok=True)
class_counts = defaultdict(int)

print(f"총 {len(signatures)}개의 시그니처에서 I/Q 이미지 생성을 시작합니다...")

# =============================================================================
# STEP 2: 각 시그니처를 순회하며 I/Q 이미지 생성 및 저장
# =============================================================================
for i, signature in enumerate(signatures):
    complex_arr = signature['signature']
    class_name = signature['class_name']
    
    class_dir = os.path.join(output_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    class_counts[class_name] += 1
    img_filename = f"{class_counts[class_name]:04d}.png"
    img_path = os.path.join(class_dir, img_filename)

    real_part = np.real(complex_arr).T
    imag_part = np.imag(complex_arr).T
    
    epsilon = 1e-9
    max_val = np.percentile(np.abs(complex_arr), 99.9) + epsilon
    
    real_part_norm = np.clip(real_part / max_val, -1.0, 1.0)
    imag_part_norm = np.clip(imag_part / max_val, -1.0, 1.0)
    
    real_uint8 = ((real_part_norm + 1.0) / 2.0 * 255).astype(np.uint8)
    imag_uint8 = ((imag_part_norm + 1.0) / 2.0 * 255).astype(np.uint8)

    H, W = real_part.shape
    rgb_image_uint8 = np.zeros((H, W, 3), dtype=np.uint8)
    rgb_image_uint8[..., 0] = real_uint8
    rgb_image_uint8[..., 1] = imag_uint8

    final_image = resize_with_padding(rgb_image_uint8, target_size=(224, 224))
    final_image_bgr = cv2.cvtColor(final_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(img_path, final_image_bgr)

print(f"\n✅ I/Q 이미지 저장 완료! → {os.path.abspath(output_dir)}")