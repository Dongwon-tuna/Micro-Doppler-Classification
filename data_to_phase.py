import numpy as np
import matplotlib.pyplot as plt
import os
from collections import defaultdict
import cv2
from PIL import Image

plt.switch_backend('Agg')

# ----------------------------------------------------
# 0. 리사이즈 헬퍼 함수 정의 (변경 없음)
# ----------------------------------------------------
def resize_with_padding(image, target_size=(224, 224)):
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

# ----------------------------------------------------
# 1. 파일 로드 및 기본 설정
# ----------------------------------------------------
filename = "moving_target_dataset.npy"
signatures = np.load(filename, allow_pickle=True)

# "Raw" 위상 이미지를 저장할 새로운 디렉토리 설정
output_dir = "raw_phase_images_224x224"
os.makedirs(output_dir, exist_ok=True)
class_counts = defaultdict(int)
print(f"총 {len(signatures)}개의 시그니처를 발견했습니다. 순수 224x224 Raw 위상 이미지 생성을 시작합니다...")

# ----------------------------------------------------
# 2. 각 시그니처를 순회하며 이미지 생성 및 저장
# ----------------------------------------------------
for i, signature in enumerate(signatures):
    complex_arr = signature['signature']
    
    # === ★★★ 핵심 변경 부분: np.unwrap() 과정을 제거 ★★★ ===
    phase_arr = np.angle(complex_arr).T   # 위상 정보 추출 및 전치
    arr_to_plot = phase_arr               # 펼치지 않은 Raw 데이터를 그대로 사용
    
    class_name = signature['class_name']
    
    class_dir = os.path.join(output_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    class_counts[class_name] += 1
    img_filename = f"{class_counts[class_name]:04d}.png"
    img_path = os.path.join(class_dir, img_filename)

    # 데이터 비율에 맞는 Figure 생성 (세로줄 문제 방지)
    H, W = arr_to_plot.shape
    if H == 0 or W == 0:
        continue
    fig = plt.figure(figsize=(W/100, H/100), frameon=False, dpi=100)

    ax = plt.Axes(fig, [0., 0., 1., 1.])
    ax.set_axis_off()
    fig.add_axes(ax)
    
    im = ax.imshow(arr_to_plot, cmap='jet', aspect='auto')
    
    fig.canvas.draw()
    img_data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(fig.canvas.get_width_height()[::-1] + (3,))
    
    bbox = im.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    x0, y0, width, height = bbox.extents * fig.dpi
    x0, y0, width, height = int(x0), int(y0), int(width), int(height)
    
    if width == 0 or height == 0:
        plt.close(fig)
        continue
        
    cropped_image_pil = Image.fromarray(img_data).crop((x0, img_data.shape[0] - (y0 + height), x0 + width, img_data.shape[0] - y0))
    cropped_image_np = np.array(cropped_image_pil)
    
    cropped_image_bgr = cv2.cvtColor(cropped_image_np, cv2.COLOR_RGB2BGR)
    final_image = resize_with_padding(cropped_image_bgr, target_size=(224, 224))
    cv2.imwrite(img_path, final_image)
    
    plt.close(fig)

# ----------------------------------------------------
# 3. 결과 출력
# ----------------------------------------------------
print("\n📊 클래스별 Raw 위상 이미지 수:")
for cls, count in class_counts.items():
    print(f"  - {cls}: {count}개")

print(f"\n✅ 순수 224x224 Raw 위상 이미지 저장 완료! → {os.path.abspath(output_dir)}")