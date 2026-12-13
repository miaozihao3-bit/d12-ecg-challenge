"""unzip_ptbxl.py —— 解压 PTB-XL 数据集"""
import zipfile
import os

zip_path = r'E:\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3 (4).zip'
extract_dir = r'D:\obsidian\obsidian\竞赛\ptb_xl'

os.makedirs(extract_dir, exist_ok=True)

print(f"解压 {zip_path}")
print(f"到 {extract_dir}")

with zipfile.ZipFile(zip_path, 'r') as zf:
    names = zf.namelist()
    print(f"压缩包内文件数: {len(names)}")
    print(f"前10个文件:")
    for n in names[:10]:
        print(f"  {n}")
    
    # 检查是否有 records500 目录
    has_500 = any('records500' in n for n in names)
    has_100 = any('records100' in n for n in names)
    print(f"\n包含 records500: {has_500}")
    print(f"包含 records100: {has_100}")
    
    print("\n开始解压...")
    zf.extractall(extract_dir)
    print("解压完成!")

# 列出解压后的目录结构
print("\n=== 解压后目录结构 ===")
for root, dirs, files in os.walk(extract_dir):
    level = root.replace(extract_dir, '').count(os.sep)
    indent = '  ' * level
    print(f'{indent}{os.path.basename(root)}/')
    if level < 2:
        subindent = '  ' * (level + 1)
        for file in files[:5]:
            print(f'{subindent}{file}')
        if len(files) > 5:
            print(f'{subindent}... 共{len(files)}个文件')
    if level >= 2:
        break
