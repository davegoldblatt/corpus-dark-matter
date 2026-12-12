import sys, zipfile, os, hashlib, shutil, stat, csv
from pathlib import Path
p=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2])
repo=Path(__file__).resolve().parent
print("size",p.stat().st_size,flush=True)
h=hashlib.md5()
with p.open('rb') as f:
 for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
print(h.hexdigest())
assert h.hexdigest()=='db5d14a4ffd1e2b9448a694f3b7a87c2'
with zipfile.ZipFile(p) as z, (repo/'archive_manifest.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['file','bytes','crc32','copied'])
 print(len(z.infolist()),sum(i.file_size for i in z.infolist()))
 for i in z.infolist():
  name=i.filename; path=Path(name)
  assert not path.is_absolute() and '..' not in path.parts and not stat.S_ISLNK(i.external_attr>>16)
  if i.is_dir():continue
  if path.parts[0].startswith("LostCities"):path=Path(*path.parts[1:])
  copy=(path.parts[0]!='__MACOSX' and not path.name.startswith('.') and (i.file_size<5000000 or path.parts[0] in ['roadknots','admissible_regions','raw','estimate','processed']) and path.suffix.lower() not in ['.pyc','.exe','.o'])
  w.writerow([name,i.file_size,format(i.CRC,'08x'),int(copy)])
  if copy:
   dest=out/path
   dest.parent.mkdir(parents=True,exist_ok=True)
   with z.open(i) as src, dest.open('wb') as g: shutil.copyfileobj(src,g)
