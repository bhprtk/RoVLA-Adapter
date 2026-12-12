import zipfile, os, shutil
Z = '/workspace/tmp/assets.zip'
P = 'inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets/'
D = '/workspace/LIBERO-plus/libero/libero/assets/'
z = zipfile.ZipFile(Z)
files = [i for i in z.infolist() if not i.is_dir() and i.filename.startswith(P)]
fix = []
for i in files:
    t = D + i.filename[len(P):]
    if not os.path.exists(t) or os.path.getsize(t) != i.file_size:
        fix.append(i)
print(f'Total files in zip: {len(files)} | missing or incomplete: {len(fix)}')
for i in fix:
    t = D + i.filename[len(P):]
    os.makedirs(os.path.dirname(t), exist_ok=True)
    with z.open(i) as src, open(t, 'wb') as dst:
        shutil.copyfileobj(src, dst)
print(f'Fixed {len(fix)} files. Done.')
