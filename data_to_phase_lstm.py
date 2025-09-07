import numpy as np
import matplotlib.pyplot as plt
import os
from collections import defaultdict
import cv2
from PIL import Image # 이미지 자르기를 위해 PIL 라이브러리 사용

# Matplotlib의 백엔드를 'Agg'로 설정하여 GUI 없이 이미지 생성 (필수)
plt.switch_backend('Agg')

# ----------------------------------------------------
# 0. 리사이즈 헬퍼 함수 정의 (변경 없음)
# ----------------------------------------------------
def resize_with_padding(image, target_size=(224, 224)):
    """
    이미지의 비율을 유지하면서 리사이즈하고, 남는 공간은 검은색으로 채웁니다.
    """
    h, w = image.shape[:2]
    if len(image.shape) == 3:
        c = image.shape[2]
    else:
        c = 1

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

# 위상 이미지를 저장할 새로운 디렉토리 설정
output_dir = "phase_images_224x224"
os.makedirs(output_dir, exist_ok=True)

class_counts = defaultdict(int)

print(f"총 {len(signatures)}개의 시그니처를 발견했습니다. 순수 224x224 위상 이미지 생성을 시작합니다...")

# ----------------------------------------------------
# 2. 각 시그니처를 순회하며 이미지 생성 및 저장
# ----------------------------------------------------
for i, signature in enumerate(signatures):
    # === ★★★ 핵심 변경 부분 1: 크기(Magnitude) 대신 위상(Phase) 정보 추출 ===
    complex_arr = signature['signature'] # 원본 복소수 데이터
    phase_arr = np.angle(complex_arr).T   # 위상 정보 추출 및 전치
    arr_to_plot = np.unwrap(phase_arr, axis=0) # 시간축(axis=0)으로 위상 펼치기
    
    class_name = signature['class_name']
    
    class_dir = os.path.join(output_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)

    class_counts[class_name] += 1
    img_filename = f"{class_counts[class_name]:04d}.png"
    img_path = os.path.join(class_dir, img_filename)

    # === 순수 픽셀 데이터만 추출하여 리사이즈 (자르기 로직은 변경 없음) ===
    fig = plt.figure(frameon=False)
    ax = plt.Axes(fig, [0., 0., 1., 1.])
    ax.set_axis_off()
    fig.add_axes(ax)

    # === ★★★ 핵심 변경 부분 2: 위상 데이터를 imshow로 그림 ===
    # vmax, vmin을 제거하여 각 위상 데이터의 범위에 맞게 자동으로 색상이 조절되도록 함
    im = ax.imshow(arr_to_plot, cmap='jet', aspect='auto')
    
    # 1. Figure를 렌더링하고 픽셀 데이터 추출
    fig.canvas.draw()
    img_data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(fig.canvas.get_width_height()[::-1] + (3,))
    
    # 2. 실제 이미지 데이터가 그려진 Axes 영역의 위치 계산
    bbox = im.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    x0, y0, width, height = bbox.extents * fig.dpi
    x0, y0, width, height = int(x0), int(y0), int(width), int(height)
    
    # 3. Pillow (PIL)를 사용하여 이미지 자르기
    cropped_image_pil = Image.fromarray(img_data).crop((x0, img_data.shape[0] - (y0 + height), x0 + width, img_data.shape[0] - y0))
    cropped_image_np = np.array(cropped_image_pil)

    # 4. RGB (Pillow) -> BGR (OpenCV) 변환
    cropped_image_bgr = cv2.cvtColor(cropped_image_np, cv2.COLOR_RGB2BGR)

    # 5. 정의된 함수를 사용해 224x224 크기로 리사이즈 및 패딩
    final_image = resize_with_padding(cropped_image_bgr, target_size=(224, 224))
    
    # 6. 최종 이미지를 OpenCV를 사용하여 저장
    cv2.imwrite(img_path, final_image)
    
    plt.close(fig) # 메모리 해제

# ----------------------------------------------------
# 3. 결과 출력
# ----------------------------------------------------
print("\n📊 클래스별 위상 이미지 수:")
for cls, count in class_counts.items():
    print(f"  - {cls}: {count}개")

print(f"\n✅ 순수 224x224 위상 이미지 저장 완료! → {os.path.abspath(output_dir)}")