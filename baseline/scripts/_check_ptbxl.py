import os, glob

base = r'D:\obsidian\obsidian\竞赛\ptb_xl\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3'

print('=== records500 ===')
r500 = os.path.join(base, 'records500')
print(f'子目录: {len(os.listdir(r500))}/22')
fs = glob.glob(os.path.join(r500, '**', '*.dat'), recursive=True)
print(f'.dat文件: {len(fs)}/21837')
print(f'总大小: {sum(os.path.getsize(f) for f in fs)/1024/1024:.0f} MB')

print()
print('=== records100 ===')
r100 = os.path.join(base, 'records100')
print(f'子目录: {len(os.listdir(r100))}/22')
fs2 = glob.glob(os.path.join(r100, '**', '*.dat'), recursive=True)
print(f'.dat文件: {len(fs2)}/21837')

print()
print('=== 元数据 ===')
csv1 = os.path.join(base, 'ptbxl_database.csv')
csv2 = os.path.join(base, 'scp_statements.csv')
print(f'ptbxl_database.csv: {os.path.getsize(csv1)/1024:.0f} KB')
print(f'scp_statements.csv: {os.path.getsize(csv2)/1024:.0f} KB')
