"""Optional aircraft extension for the existing Chicago Studio. Original code unchanged."""
import csv, datetime as dt, gzip, http.server, io, json, math, os, re, runpy, subprocess, sys, tarfile, threading, urllib.parse, urllib.request
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

STUDIO=Path(__file__).resolve().parent
ROOT=STUDIO.parent
PROJECT=ROOT/'multiview_geometry'
CACHE=ROOT/'aircraft_data'; CACHE.mkdir(exist_ok=True)
UTC=dt.timezone.utc
KNOWN={'20261214T130447':'2026-12-14T19:04:52.900Z','20261214T130802':'2026-12-14T19:08:08.067Z','20261214T131548':'2026-12-14T19:15:54.400Z'}
GROUND=147.197
FIELDS=['timestamp_utc','aircraft_id','lat','lon','altitude_wgs84_m','callsign']
ARCHIVE_LOCKS = {}
ARCHIVE_LOCKS_GUARD = threading.Lock()

def iso(t): return dt.datetime.fromtimestamp(t,UTC).isoformat(timespec='milliseconds').replace('+00:00','Z')
def timestamp(s):
    d=dt.datetime.fromisoformat(s.replace('Z','+00:00'))
    if d.tzinfo is None: raise ValueError('Use an ISO timestamp with a UTC offset.')
    return d.timestamp()
def clip_time(name,override=''):
    m=re.match(r'^(\d{8})[T_]?(\d{6})(?:[._]|$)',Path(name).name)
    if not m:
        if override:
            t=timestamp(override); key=dt.datetime.fromtimestamp(t,ZoneInfo('America/Chicago')).strftime('%Y%m%dT%H%M%S'); return key,t,'user-entered UTC'
        raise ValueError('Filename has no supported recording date/time. Enter a valid recording timestamp.')
    key=m.group(1)+'T'+m.group(2)
    if override: return key,timestamp(override),'user-entered UTC'
    if key in KNOWN: return key,timestamp(KNOWN[key]),'previously estimated from visible clock'
    d=dt.datetime.strptime(key,'%Y%m%dT%H%M%S').replace(tzinfo=ZoneInfo('America/Chicago'))
    return key,d.timestamp(),'filename interpreted as Chicago local time; unverified'

def source_dirs():
    home=Path.home()
    yield CACHE
    yield home/'Desktop'
    yield home/'Downloads'
    visual=home/'.codex/visualizations'
    if visual.is_dir():
        yield from visual.glob('**/chicago-adsb-validation')
    yield from Path('/private/tmp').glob('chicago-adsb-20*')
    yield from Path('/tmp').glob('chicago-adsb-20*')

def csv_rows(path,start,end):
    rows=[]
    with path.open(newline='',encoding='utf-8-sig') as f:
        rd=csv.DictReader(f)
        if not set(FIELDS[:5]).issubset(rd.fieldnames or []): return []
        for r in rd:
            try:
                t=timestamp(r['timestamp_utc']); lat=float(r['lat']); lon=float(r['lon']); alt=float(r['altitude_wgs84_m'])
                if not all(map(math.isfinite,(t,lat,lon,alt))) or not (start<=t<=end): continue
                if not (40.5<=lat<=43.3 and -89.3<=lon<=-86): continue
                key=(r.get('icao24') or r['aircraft_id']).strip()
                if not key: continue
                rows.append((t,key,lat,lon,alt,r.get('callsign') or ''))
            except (ValueError,TypeError,KeyError,OverflowError): continue
    return rows

def csv_text(rows):
    f=io.StringIO(); w=csv.writer(f,lineterminator='\n'); w.writerow(FIELDS)
    for t,k,lat,lon,alt,call in sorted(set(rows)):
        w.writerow([iso(t),k,lat,lon,round(alt,3),call])
    return f.getvalue()

def archive_parts(day):
    tag=f'v{day:%Y.%m.%d}-planes-readsb-prod-0'
    # Existing temporary archives from the earlier workflow: only reuse if the
    # metadata file confirms all parts, or the known Dec 14 two-part set exists.
    local_dirs=list(source_dirs())+[CACHE/tag]
    for d in local_dirs:
        parts=sorted(d.glob(tag+'.tar.a?'))
        if not parts: continue
        for manifest in (d/'release.json',d/'manifest.json',Path('/private/tmp')/f'chicago-adsb-{day:%b%d}-release.json'.lower()):
            if manifest.exists():
                try:
                    assets=json.loads(manifest.read_text())['assets']; assets=[a for a in assets if a['name'].startswith(tag+'.tar.')]
                    if assets and all((d/a['name']).is_file() and (d/a['name']).stat().st_size==a['size'] for a in assets):
                        return sorted(d/a['name'] for a in assets)
                except (OSError,ValueError,KeyError): pass
        # No manifest: do not silently treat a partial archive as complete.
    return []

def download_day(day):
    tag=f'v{day:%Y.%m.%d}-planes-readsb-prod-0'; dest=CACHE/tag; dest.mkdir(exist_ok=True)
    url=f'https://api.github.com/repos/adsblol/globe_history_{day.year}/releases/tags/{tag}'
    req=urllib.request.Request(url,headers={'User-Agent':'Chicago-Calibration-Studio/aircraft-auto','Accept':'application/vnd.github+json'})
    with urllib.request.urlopen(req,timeout=30) as response: release=json.load(response)
    assets=sorted((a for a in release['assets'] if a['name'].startswith(tag+'.tar.')),key=lambda a:a['name'])
    if not assets: raise RuntimeError('No supported trace archive for this date.')
    if len(assets)>26: raise RuntimeError('Unexpected archive layout.')
    for asset in assets:
        name=asset['name']; size=int(asset['size']); target=dest/name
        if Path(name).name!=name: raise ValueError('Invalid archive filename')
        if target.exists() and target.stat().st_size==size: continue
        # Reuse a matching-size part downloaded by the previous workflow.
        old=next((d/name for d in source_dirs() if (d/name).is_file() and (d/name).stat().st_size==size),None)
        if old is not None and old.resolve()!=target.resolve():
            import shutil
            shutil.copy2(old,target); continue
        partial=target.with_suffix(target.suffix+'.part')
        print('ADS-B archive download:',name,size,flush=True)
        subprocess.run(['/usr/bin/curl','-fL','--retry','2','--max-time','1800','--max-filesize',str(size),asset['browser_download_url'],'-o',str(partial)],check=True)
        if partial.stat().st_size!=size: raise OSError('Archive part incomplete: '+name)
        partial.replace(target)
    (dest/'manifest.json').write_text(json.dumps(release))
    return [dest/a['name'] for a in assets]

def extract(parts,start,end):
    # Concatenate the published split tar stream without extracting files onto disk.
    proc=subprocess.Popen(['cat']+[str(p) for p in parts],stdout=subprocess.PIPE)
    result=[]
    area=re.compile(rb',\s*(?:40|41|42|43)\.\d+\s*,\s*-(?:86|87|88|89)\.\d+\s*,')
    try:
        with tarfile.open(fileobj=proc.stdout,mode='r|*') as archive:
            for item in archive:
                if not item.isfile() or '/traces/' not in item.name or 'trace_full_' not in item.name: continue
                raw=archive.extractfile(item).read()
                if raw.startswith(b'\x1f\x8b'): raw=gzip.decompress(raw)
                if not area.search(raw): continue
                flight=json.loads(raw)
                if flight.get('dbFlags',0)&1: continue
                call=''; base=flight['timestamp']; key=flight['icao']
                for p in flight['trace']:
                    t=base+p[0]; detail=(p[8] or {}) if len(p)>8 else {}
                    if isinstance(detail,dict): call=(detail.get('flight') or '').strip() or call
                    if not start<=t<=end or len(p)<7: continue
                    lat,lon=p[1:3]
                    if not (isinstance(lat,(float,int)) and isinstance(lon,(float,int)) and 40.5<=lat<=43.3 and -89.3<=lon<=-86): continue
                    if p[6]&1 or (len(p)>9 and p[9] not in ('adsb_icao','adsb_icao_nt')): continue
                    alt=p[10] if len(p)>10 else None
                    if alt is None and p[6]&8: alt=p[3]
                    if alt is None and isinstance(detail,dict): alt=detail.get('alt_geom')
                    if not isinstance(alt,(int,float)) or not math.isfinite(alt) or alt<200: continue
                    result.append((t,key,lat,lon,alt*.3048,call))
        # tar reader can stop at end-of-archive padding before cat finishes.
        # Drain remaining bytes so a successful full stream is distinguishable.
        while proc.stdout.read(1024*1024): pass
        if proc.wait(): raise OSError('Archive stream failed')
    finally:
        proc.stdout.close()
        if proc.poll() is None: proc.terminate(); proc.wait()
    return result

def resolve_clip(name,override='',download=False,duration=10):
    key,t,confidence=clip_time(name,override); daypart,stamp=key.split('T')
    duration=max(0,min(float(duration),300)); lo=t-30; hi=t+duration+30
    # Existing earlier CSVs only cover their narrow original windows; reuse for
    # the known short clips, not unrelated recording times.
    cache=CACHE/f'{key}-{round(t*1000)}-{math.ceil(duration)}.csv'
    candidates=[]
    if cache.exists(): candidates.append((cache,'local full-window cache'))
    try: same_time=not override or abs(t-clip_time(name)[1])<1
    except ValueError: same_time=False
    if same_time:
        for d in source_dirs():
            for fn,desc in [(f'adsb-{daypart}-{stamp}.csv','existing regional records'),(f'adsb-in-frame-{daypart}-{stamp}.csv','existing camera-filtered records')]:
                p=d/fn
                if p.is_file(): candidates.append((p,desc))
    candidates.sort(key=lambda item: 'camera-filtered' in item[1])
    for path,desc in candidates:
        if duration>12 and path!=cache: continue
        rows=csv_rows(path,lo,hi)
        if rows and any(t-15<=r[0]<=t+duration+15 for r in rows):
            return {'utc':iso(t),'time_basis':confidence,'csv':csv_text(rows),'source':desc,'aircraft':len({r[1] for r in rows})}
    days={dt.datetime.fromtimestamp(x,UTC).date() for x in (lo,hi)}
    parts=[]
    for day in sorted(days):
        p=archive_parts(day)
        if not p and download:
            with ARCHIVE_LOCKS_GUARD:
                lock = ARCHIVE_LOCKS.setdefault(day, threading.Lock())
            with lock:
                p = archive_parts(day) or download_day(day)
        if not p: return {'utc':iso(t),'time_basis':confidence,'needs_archive':True,'message':f'No complete local archive for {day}. Enable download for this date; daily archives may be large.'}
        parts.append(p)
    rows=[]
    for p in parts: rows.extend(extract(p,lo,hi))
    if not rows: return {'utc':iso(t),'time_basis':confidence,'message':'No usable ADS-B geometric-altitude observations for this time window.'}
    text = csv_text(rows)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=CACHE, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temp.replace(cache)
        finally:
            temp.unlink(missing_ok=True)
    return {'utc':iso(t),'time_basis':confidence,'csv':text,'source':'adsb.lol daily trace archive (regional, not camera-filtered)','aircraft':len({r[1] for r in rows})}

def config():
    fit=json.loads((PROJECT/'projects/chicago_arkadia/chicago_expanded_camera_fit.json').read_text())
    data=json.loads((PROJECT/'projects/hybrid_map/hybrid_volumes.json').read_text())
    buildings=[]
    for b in data:
        p=b.get('points',[])
        if len(p)>=6 and len(p)%2==0 and all(isinstance(a,list) and len(a)==3 for a in p): buildings.append(p)
    R=fit['rotation_world_to_camera']; t=fit['translation_world_to_camera_m']; C=[-sum(R[j][i]*t[j] for j in range(3)) for i in range(3)]
    return {'origin':fit['world_origin'],'buildings':buildings,'center':C,'ground':GROUND}

def main():
    htmls=[p for p in STUDIO.glob('*.html') if 'Aircraft tracking' in p.read_text(errors='replace')]
    if not htmls:
        htmls=[p for p in STUDIO.rglob('index.html') if 'Aircraft tracking' in p.read_text(errors='replace')]
    if len(htmls)!=1: raise SystemExit('Could not uniquely locate the existing Aircraft tracking HTML. Original app was not changed.')
    html=htmls[0]; print('Using unchanged Studio HTML:',html,flush=True)
    if not (STUDIO/'aircraft-geometry.js').is_file(): raise SystemExit('Existing aircraft-geometry.js missing.')
    config() # fail early if the real city data are absent
    original_server=http.server.ThreadingHTTPServer
    class ExtendedServer(original_server):
        def __init__(self,address,handler,*args,**kwargs):
            class Handler(handler):
                def send_auto(self,body,kind='application/json',status=200):
                    if isinstance(body,str): body=body.encode('utf-8')
                    self.send_response(status); self.send_header('Content-Type',kind+'; charset=utf-8'); self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(body)
                def do_GET(self):
                    url=urllib.parse.urlsplit(self.path); path=url.path
                    if path=='/':
                        page=html.read_text(); script='<script type="module" src="/aircraft-auto.js"></script>'
                        if '</body>' not in page.lower(): return self.send_auto(page+script,'text/html')
                        pos=page.lower().rfind('</body>'); return self.send_auto(page[:pos]+script+page[pos:],'text/html')
                    if path=='/aircraft-auto.js': return self.send_auto((STUDIO/'aircraft_auto.js').read_bytes(),'text/javascript')
                    if path=='/aircraft-geometry.js': return self.send_auto((STUDIO/'aircraft-geometry.js').read_bytes(),'text/javascript')
                    if path=='/api/aircraft-auto-config': return self.send_auto(json.dumps(config()))
                    if path=='/api/aircraft-auto':
                        if self.headers.get('X-Chicago-Aircraft')!='1': return self.send_auto(json.dumps({'error':'Use the local Studio UI.'}),status=403)
                        q=urllib.parse.parse_qs(url.query); get=lambda k,d='':q.get(k,[d])[0]
                        try:
                            result=resolve_clip(get('file'),get('utc'),get('download')=='1',get('duration','10'))
                            return self.send_auto(json.dumps(result))
                        except Exception as e: return self.send_auto(json.dumps({'error':str(e)}),status=400)
                    return super().do_GET()
            super().__init__(address,Handler,*args,**kwargs)
    http.server.ThreadingHTTPServer=ExtendedServer
    sys.path.insert(0,str(STUDIO)); sys.argv[0]=str(STUDIO/'studio.py')
    runpy.run_path(str(STUDIO/'studio.py'),run_name='__main__')

if __name__=='__main__': main()
