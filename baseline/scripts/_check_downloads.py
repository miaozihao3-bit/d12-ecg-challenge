import os, glob

p = r'D:\obsidian\obsidian\竞赛\ptb_xl'
print('=== PTB-XL ===')
print(f'目录存在: {os.path.exists(p)}')
rdir = os.path.join(p, 'records100')
if os.path.exists(rdir):
    dirs = os.listdir(rdir)
    fs = glob.glob(os.path.join(rdir, '**', '*.dat'), recursive=True) + \
         glob.glob(os.path.join(rdir, '**', '*.hea'), recursive=True)
    total_size = sum(os.path.getsize(f) for f in fs) / 1024 / 1024
    print(f'records100 子目录: {len(dirs)}/22')
    print(f'文件数: {len(fs)}')
    print(f'总大小: {total_size:.1f} MB')
    print(f'子目录: {dirs}')
else:
    print('records100 不存在')

print()
p2 = r'D:\obsidian\obsidian\竞赛\cpsc2018'
print('=== CPSC 2018 ===')
print(f'目录存在: {os.path.exists(p2)}')
if os.path.exists(p2):
    for f in os.listdir(p2):
        fp = os.path.join(p2, f)
        if os.path.isfile(fp):
            print(f'  {f}: {os.path.getsize(fp)/1024/1024:.1f} MB')
        else:
            print(f'  {f}/ (目录)')
