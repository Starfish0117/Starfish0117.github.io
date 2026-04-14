import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from ultralytics import RTDETR
from pathlib import Path
import matplotlib

# 设置后端
matplotlib.use('Agg')

# ================= 核心配置区域 =================
MODEL_PATH = r'E:\RTDETR-20251219\RTDETR-main\runs\train\r18-pcb3000\weights\best.pt'
# 这里现在可以填【单张图片路径】或【文件夹路径】
SOURCE_DIR = r'E:\pcb3000\prepare'
OUTPUT_DIR = 'runs/detect/GROUNDTRUTH'
CONF_THRES = 0.5
IOU_THRES = 0.45

# --- 样式配置 ---
LINE_WIDTH = 3           # 框的线宽
FONT_SIZE = 14             # 字体大小
FONT_FAMILY = 'sans-serif' # 字体类型
FONT_WEIGHT = 'normal'     # 字体粗细 ('normal' 或 'bold')

COLORS_PALETTE = [
    '#FF8C00',  # 1. 深赤红 (Crimson)
    '#800000',  # 2. 钴蓝色 (Cobalt Blue)
    '#8B008B',  # 3. 暗洋红 (Dark Magenta)
    '#D81B60',  # 4. 铁锈橙 (Rust/Mahogany)
    '#C00000',  # 5. 鸢尾紫 (Iris Purple)
    '#FF00FF',  # 6. 海军蓝 (Navy)
    '#B8336A',  # 7. 莓果红 (Berry Rose)
    '#D2691E',  # 8. 巧克力色 (Chocolate)
    '#6A0DAD',  # 9. 皇家紫 (Royal Purple)
    '#8B4513'   # 10. 马鞍棕 (Saddle Brown)
]
# ===============================================

def is_overlapping(box1, box2):
    """检查两个矩形是否重叠"""
    b1_x1, b1_y1, b1_x2, b1_y2 = box1
    b2_x1, b2_y1, b2_x2, b2_y2 = box2

    if (b1_x2 < b2_x1 or b2_x2 < b1_x1 or 
        b1_y2 < b2_y1 or b2_y2 < b1_y1):
        return False
    return True

def run_smart_plot():
    save_dir = Path(OUTPUT_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"结果将保存至: {save_dir.absolute()}")

    print(f"正在加载模型: {MODEL_PATH}...")
    try:
        model = RTDETR(MODEL_PATH)
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    # --- 【关键修改】智能判断输入是文件还是文件夹 ---
    if os.path.isfile(SOURCE_DIR):
        # 如果输入是单张图片
        print(f"检测到输入为单张图片: {SOURCE_DIR}")
        root_dir = os.path.dirname(SOURCE_DIR) # 获取父目录
        files = [os.path.basename(SOURCE_DIR)] # 只处理这一张
    elif os.path.isdir(SOURCE_DIR):
        # 如果输入是文件夹
        print(f"检测到输入为文件夹: {SOURCE_DIR}")
        root_dir = SOURCE_DIR
        supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        files = [f for f in os.listdir(SOURCE_DIR) if f.lower().endswith(supported_extensions)]
    else:
        print(f"错误: 路径不存在或格式不正确 -> {SOURCE_DIR}")
        return
    # -------------------------------------------

    print(f"共发现 {len(files)} 张图片，开始处理...")

    for i, file_name in enumerate(files):
        img_path = os.path.join(root_dir, file_name)
        
        # 1. 推理
        try:
            results = model.predict(source=img_path, imgsz=640, conf=CONF_THRES, iou=IOU_THRES, verbose=False)
            result = results[0]
        except Exception as e:
            print(f"跳过图片 {file_name}: 推理出错 {e}")
            continue

        # 2. 准备画布
        img_bgr = cv2.imread(img_path)
        if img_bgr is None: continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = img_rgb.shape
        
        # 保持原图分辨率
        my_dpi = 120
        fig, ax = plt.subplots(figsize=(w/my_dpi, h/my_dpi), dpi=my_dpi)
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        ax.axis('off')
        ax.imshow(img_rgb)
        
        # 3. 提取并排序框信息
        detections = []
        boxes = result.boxes
        for box in boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            conf = float(box.conf)
            cls_id = int(box.cls)
            detections.append({
                'xyxy': xyxy, 
                'conf': conf, 
                'cls': cls_id,
                'x_center': (xyxy[0] + xyxy[2]) / 2  # 用于排序
            })
        
        # 按 X 轴中心排序
        detections.sort(key=lambda x: x['x_center'])

        occupied_text_areas = []

        # 4. 绘制
        for det in detections:
            x1, y1, x2, y2 = det['xyxy']
            conf = det['conf']
            cls_id = det['cls']
            
            # 安全获取类别名
            if cls_id in result.names:
                label_name = result.names[cls_id]
            else:
                label_name = f"Unknown-{cls_id}"

            color = COLORS_PALETTE[cls_id % len(COLORS_PALETTE)]
            
            # --- 绘制检测框 ---
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, 
                linewidth=LINE_WIDTH, 
                edgecolor=color,
                facecolor='none'
            )
            ax.add_patch(rect)
            
            # --- 智能绘制标签 ---
            label_text = f"{label_name} {conf:.2f}"
            
            # 估算文本宽高
            text_w = len(label_text) * FONT_SIZE * 0.6
            text_h = FONT_SIZE * 1.5 
            
            base_y = y1 - text_h * 0.2 if y1 > text_h else y1 + text_h
            
            txt_x1 = x1
            txt_y1 = base_y - text_h
            txt_x2 = x1 + text_w
            txt_y2 = base_y
            
            proposed_box = [txt_x1, txt_y1, txt_x2, txt_y2]
            
            # --- 防碰撞逻辑 ---
            max_attempts = 10
            shift_step = text_h * 1.05
            
            for _ in range(max_attempts):
                collision = False
                for occupied in occupied_text_areas:
                    if is_overlapping(proposed_box, occupied):
                        collision = True
                        break
                
                if collision:
                    proposed_box[1] -= shift_step
                    proposed_box[3] -= shift_step
                    if proposed_box[1] < 0:
                         proposed_box[1] = y2 + 5
                         proposed_box[3] = y2 + 5 + text_h
                else:
                    break
            
            final_text_y = proposed_box[3] 
            occupied_text_areas.append(proposed_box)

            # 绘制标签
            plt.text(
                proposed_box[0], final_text_y, 
                label_text, 
                color='white', 
                fontsize=FONT_SIZE, 
                fontname=FONT_FAMILY,
                fontweight=FONT_WEIGHT, # <--- 修正：使用变量 FONT_WEIGHT
                verticalalignment='bottom',
                bbox=dict(
                    facecolor=color,
                    alpha=0.75, 
                    edgecolor='none', 
                    pad=1.0
                )
            )

        # 保存
        save_path = save_dir / file_name
        plt.savefig(save_path, dpi=my_dpi, pad_inches=0, bbox_inches='tight')
        plt.close(fig)

        if (i + 1) % 10 == 0:
            print(f"进度: {i + 1}/{len(files)}")

    print("全部完成！")

if __name__ == '__main__':
    run_smart_plot()