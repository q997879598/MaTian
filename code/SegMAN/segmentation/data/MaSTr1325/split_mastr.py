import os
import random
import glob

# ================= 配置区域 =================
# 数据集绝对路径
DATA_ROOT = '/root/autodl-tmp/SegMAN/segmentation/data/MaSTr1325'
IMG_DIR = 'images'
MASK_DIR = 'masks'

# 划分比例 (80% 训练, 20% 验证)
TRAIN_RATIO = 0.8
# 固定随机种子，确保每次运行结果一致
SEED = 42 
# ===========================================

def main():
    img_path = os.path.join(DATA_ROOT, IMG_DIR)
    mask_path = os.path.join(DATA_ROOT, MASK_DIR)
    
    print(f"正在扫描图片目录: {img_path}")
    
    # 1. 获取所有 jpg 图片
    all_jpgs = glob.glob(os.path.join(img_path, "*.jpg"))
    valid_stems = []
    
    print(f"找到 {len(all_jpgs)} 张 JPG 图片，开始校验掩码...")

    # 2. 校验对应掩码是否存在 (MaSTr的掩码通常带有 'm' 后缀)
    for p in all_jpgs:
        filename = os.path.basename(p)
        stem = os.path.splitext(filename)[0] # 去掉 .jpg
        
        # 构造对应的 mask 文件名：文件名 + m + .png
        # 例如: 001.jpg -> 001m.png
        mask_name = f"{stem}m.png"
        mask_file = os.path.join(mask_path, mask_name)
        
        if os.path.exists(mask_file):
            valid_stems.append(stem)
        else:
            print(f"❌ 警告: 图片 {filename} 缺少对应的掩码 {mask_name}，已跳过。")

    total = len(valid_stems)
    if total == 0:
        print("❌ 错误: 未找到有效的图片-掩码对！请检查路径和后缀规则。")
        return

    # 3. 随机打乱
    random.seed(SEED)
    random.shuffle(valid_stems)

    # 4. 切分列表
    train_count = int(total * TRAIN_RATIO)
    val_count = total - train_count
    
    train_list = valid_stems[:train_count]
    val_list = valid_stems[train_count:]

    print("-" * 40)
    print(f"✅ 数据集划分完成 (总数: {total})")
    print(f"📘 训练集 (Train): {len(train_list)} 张 ({(len(train_list)/total)*100:.1f}%)")
    print(f"📙 验证集 (Val):   {len(val_list)} 张 ({(len(val_list)/total)*100:.1f}%)")
    print("-" * 40)

    # 5. 写入 txt 文件 (覆盖旧文件)
    train_txt_path = os.path.join(DATA_ROOT, 'train_images.txt')
    val_txt_path = os.path.join(DATA_ROOT, 'val_images.txt')

    with open(train_txt_path, 'w') as f:
        f.write('\n'.join(train_list))
        
    with open(val_txt_path, 'w') as f:
        f.write('\n'.join(val_list))

    print(f"文件已保存至:")
    print(f"  -> {train_txt_path}")
    print(f"  -> {val_txt_path}")
    print("\n现在你可以直接运行训练脚本了！")

if __name__ == "__main__":
    main()