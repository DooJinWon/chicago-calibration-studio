import { setRecordedAircraftTracks } from "/aircraft.js";
import {localFrame,parseTrackCsv,prepareTracks,trackAt} from '/aircraft-geometry.js';

const $=(s,p=document)=>p.querySelector(s);
const heading=[...document.querySelectorAll('h2,h3')].find(n=>n.textContent.trim()==='Aircraft tracking');
if(!heading) throw new Error('Aircraft tracking panel not found');
function field(test,root=document){return [...root.querySelectorAll('input')].find(test);}
function labelled(el){return [el.getAttribute('aria-label'),el.placeholder,...[...(el.labels||[])].map(l=>l.textContent),el.closest('label')?.textContent].join(' ');}
const csvField=()=>field(e=>e.type==='file'&&(/csv/i.test(e.accept)||/ADS.?B CSV/i.test(labelled(e))));
const timeField=()=>field(e=>/Photo time|clip start|2026-\d{2}-\d{2}T/i.test(labelled(e))&&e.type!=='file');
let aircraftPanel=heading.parentElement;
while(aircraftPanel.parentElement && !(csvField()&&aircraftPanel.contains(csvField())) && aircraftPanel!==document.body){aircraftPanel=aircraftPanel.parentElement;}
const host=document.createElement('div'); host.id='aircraft-auto-extension';
host.innerHTML=`<style>
#aircraft-auto-extension{margin:16px 0;padding:16px;background:#fff;color:#213532;border:1px solid #d9e2dd;border-radius:10px;font:14px system-ui,sans-serif}#aircraft-auto-extension *{box-sizing:border-box}#aircraft-auto-extension .aa-row{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin:8px 0}#aircraft-auto-extension button{border:1px solid #cad7d1;background:#f5f8f6;color:#183c34;border-radius:6px;padding:7px 10px;font:inherit;cursor:pointer}#aircraft-auto-extension input[type=text]{padding:7px;border:1px solid #c9d4cf;border-radius:6px;max-width:100%;width:255px;color:#142b24}#aircraft-auto-extension input[type=range]{width:100px}#aircraft-auto-extension .aa-map{display:block;width:100%;height:clamp(320px,43vw,510px);background:#142522;border-radius:8px;touch-action:none}#aircraft-auto-extension small{color:#53665f}#aircraft-auto-extension h3{margin:0;font-size:20px}#aircraft-auto-extension .aa-label{font-weight:600}#aircraft-auto-extension select{max-width:200px;padding:5px}#aircraft-auto-extension output{font-variant-numeric:tabular-nums}
</style><h3>Automatic ADS-B · 3D flight paths</h3>
<p style="margin:6px 0">Recorded ADS-B and the existing Chicago city geometry, synchronized with the uploaded clip. No change to camera calibration.</p>
<div class="aa-row"><label>Recording UTC <input id="aa-utc" type="text" placeholder="YYYY-MM-DDTHH:MM:SSZ"></label><button type="button" id="aa-reload">Reload for this time</button><label><input type="checkbox" id="aa-download"> Download missing daily archive (may be GBs)</label></div>
<div id="aa-status" role="status" style="margin:8px 0;overflow-wrap:anywhere">Upload a dated photo or MP4 using the original Open photo or MP4 control.</div>
<div class="aa-row"><button type="button" id="aa-apply" disabled>Apply CSV to video overlay</button><a id="aa-csv" hidden download="adsb-auto.csv">Save matched CSV</a><label>Aircraft <select id="aa-select"><option value="">All synchronized tracks</option></select></label></div>
<div class="aa-row"><label>Rotate <input id="aa-yaw" type="range" min="0" max="360" value="325"></label><label>Tilt <input id="aa-pitch" type="range" min="15" max="80" value="35"></label><label>Zoom <input id="aa-zoom" type="range" min="0" max="100" value="0"></label><button type="button" id="aa-city">City close-up</button><button type="button" id="aa-fit">Fit aircraft</button><output id="aa-clock"></output></div>
<canvas class="aa-map" id="aa-map" aria-label="Chicago three-dimensional aircraft trajectories"></canvas>
<small>Map: same local Chicago building coordinates; aircraft geometric altitudes and recorded interpolation. Cyan trails are recorded predictions, not visual detections. City building heights and camera center are approximate; yellow view rays, when available, use the selected estimate and ignore roll. Off-screen aircraft may also appear here.</small>`;
if(aircraftPanel===document.body){heading.insertAdjacentElement('afterend',host);}else{aircraftPanel.appendChild(host);}
const el=id=>$('#'+id,host); const status=el('aa-status'), utc=el('aa-utc'), autoDownload=el('aa-download'), sel=el('aa-select'), canvas=el('aa-map'), ctx=canvas.getContext('2d');
let config=null, tracks=new Map(), overlayTracks=null, file=null, baseTime=NaN, token=0, clipURL='', timeBasis='', timeSource='', currentDuration=10, manual=false, lastDraw=0;
let loadedConfig=fetch('/api/aircraft-auto-config').then(r=>{if(!r.ok)throw Error('Map config failed');return r.json()}).then(c=>{config=c;return c}).catch(e=>{status.textContent=String(e);throw e});
function setField(node,value){if(!node)return false;node.value=String(value);node.dispatchEvent(new Event('input',{bubbles:true}));node.dispatchEvent(new Event('change',{bubbles:true}));return true;}
function player(){const v=aircraftPanel.querySelector('video');if(v)return v;return [...document.querySelectorAll('video')].find(x=>x.currentSrc||x.src)||null;}
function resetTracks(){tracks=new Map();overlayTracks=null;baseTime=NaN;sel.replaceChildren(new Option('All synchronized tracks',''));el('aa-apply').disabled=true;el('aa-csv').hidden=true;if(clipURL)URL.revokeObjectURL(clipURL);clipURL='';}
function updateSelect(){const old=sel.value;sel.replaceChildren(new Option('All synchronized tracks',''));for(const key of [...tracks.keys()].sort())sel.add(new Option(key,key));if(tracks.has(old))sel.value=old;}
async function useCSV(text,request){await loadedConfig;if(request!==token)return;const parsed=parseTrackCsv(text);tracks=prepareTracks(parsed.tracks,localFrame(config.origin,config.ground));overlayTracks=parsed;updateSelect();if(clipURL)URL.revokeObjectURL(clipURL);clipURL=URL.createObjectURL(new Blob([text],{type:'text/csv'}));const a=el('aa-csv');a.href=clipURL;a.download=(file?file.name.replace(/\.[^.]+$/,''):'manual')+'-adsb.csv';a.hidden=false;el('aa-apply').disabled=false;}
function applyOverlay() {
    if (!overlayTracks || !Number.isFinite(baseTime)) return;
    const label = el('aa-csv').download;
    const applied = setRecordedAircraftTracks(file, overlayTracks, utc.value, config.ground, label);
    const sync = applied ? 'Overlay synchronized' : 'Waiting for a camera estimate';
    status.textContent = [timeSource, tracks.size + ' aircraft', timeBasis, sync].filter(Boolean).join(' · ');
}
async function load(override = '') {
    if (!file) {
        status.textContent = 'Choose a photo or video first.';
        return;
    }
    const request = ++token;
    resetTracks();
    manual = false;
    if (!override) {
        utc.value = '';
        setField(timeField(), '');
    }
    status.textContent = 'Looking for local ADS-B records for ' + file.name + '…';
    try {
        await loadedConfig;
        if (request !== token) return;
        const query = new URLSearchParams({file: file.name, download: '0', duration: String(currentDuration)});
        if (override) query.set('utc', override);
        const lookup = async () => {
            const response = await fetch('/api/aircraft-auto?' + query, {headers: {'X-Chicago-Aircraft': '1'}});
            const result = await response.json();
            if (!response.ok || result.error) throw Error(result.error || 'ADS-B lookup failed');
            return result;
        };
        let result = await lookup();
        if (request !== token) return;
        if (result.needs_archive && autoDownload.checked) {
            utc.value = result.utc;
            status.textContent = 'Downloading and indexing the missing ADS-B archive. This may take several minutes.';
            query.set('download', '1');
            result = await lookup();
            if (request !== token) return;
        }
        utc.value = result.utc;
        baseTime = Date.parse(result.utc);
        timeBasis = result.time_basis || '';
        timeSource = result.source || '';
        if (!result.csv) {
            status.textContent = (result.message || 'No usable records') + ' · ' + timeBasis;
            return;
        }
        await useCSV(result.csv, request);
        if (request === token) applyOverlay();
    } catch (error) {
        if (request === token) status.textContent = 'ADS-B unavailable: ' + error.message;
    }
}

document.addEventListener('change', event => {
    const input = event.target;
    if (!(input instanceof HTMLInputElement) || !input.files?.length) return;
    const chosen = input.files[0];
    if (input.id === 'video-file') {
        file = chosen;
        currentDuration = /\.mp4$/i.test(chosen.name) ? 10 : 0;
        load();
    } else if (input === csvField()) {
        const request = ++token;
        resetTracks();
        manual = true;
        timeSource = 'Manual CSV';
        timeBasis = '';
        const time = timeField()?.value;
        if (time) utc.value = time;
        baseTime = Date.parse(utc.value);
        chosen.text().then(text => {
            if (request === token) return useCSV(text, request);
        }).then(() => {
            if (request === token) status.textContent = 'Manual CSV · ' + tracks.size + ' tracks. Enter its recording UTC if needed.';
        }).catch(error => {
            if (request === token) status.textContent = String(error);
        });
    }
}, true);

el('aa-reload').onclick = () => {
    if (!manual) {
        load(utc.value.trim());
        return;
    }
    baseTime = Date.parse(utc.value);
    setField(timeField(), utc.value);
    applyOverlay();
};
autoDownload.onchange = () => {
    if (file && !overlayTracks && !manual && autoDownload.checked) load(utc.value.trim());
};
el('aa-apply').onclick = () => {
    baseTime = Date.parse(utc.value);
    applyOverlay();
};
utc.addEventListener('change', () => {
    if (manual) {
        baseTime = Date.parse(utc.value);
        setField(timeField(), utc.value);
    }
});
document.addEventListener('studio-aircraft-media-ready', event => {
    if (event.detail === file && !manual) applyOverlay();
});
document.addEventListener('loadedmetadata', event => {
    if (event.target !== player() || !file || manual) return;
    const duration = event.target.duration;
    if (Number.isFinite(duration) && duration > 0 && Math.abs(duration - currentDuration) > 2) {
        currentDuration = duration;
        load(utc.value.trim());
    }
}, true);

function currentSeconds(){const v=player();return v&&file&&/\.(mp4|mov|m4v)$/i.test(file.name)&&Number.isFinite(v.currentTime)?v.currentTime:0;}
function pointsAt(time){const rows=[];for(const [id,track] of tracks){if(sel.value&&id!==sel.value)continue;const p=trackAt(track,time);if(p&&p.length>=3&&p.every(Number.isFinite))rows.push({id,p,track});}return rows;}
let cityMode=false;el('aa-city').onclick=()=>{cityMode=true;el('aa-zoom').value=0;};el('aa-fit').onclick=()=>{cityMode=false;el('aa-zoom').value=0;};el('aa-zoom').oninput=()=>{};
function selectedCamera(){
    const table=[...document.querySelectorAll('table')].find(t=>/Heading\s*\/\s*pitch/i.test(t.textContent)&&/Horizontal FOV/i.test(t.textContent));if(!table)return null;
    const headers=[...table.querySelectorAll('th')].map(t=>t.textContent.trim());const h=headers.findIndex(t=>/Heading\s*\/\s*pitch/i.test(t)),f=headers.findIndex(t=>/Horizontal FOV/i.test(t));if(h<0||f<0)return null;
    const options=[...aircraftPanel.querySelectorAll('select')].filter(t=>!host.contains(t));const selection=options.find(t=>/Camera estimate/i.test(labelled(t)))||options[0];const label=selection?.selectedOptions?.[0]?.textContent?.trim()||'';
    const rows=[...table.querySelectorAll('tr')].map(r=>[...r.querySelectorAll('td')].map(t=>t.textContent.trim())).filter(r=>r.length>Math.max(h,f));
    let r=rows.length===1?rows[0]:rows.find(r=>r[0]===label);if(!r){const match=label.match(/(?:up to|average)[^0-9]*(\d+)/i);if(match)r=rows.find(r=>new RegExp('\\b'+match[1]+'\\b').test(r[0]));}if(!r)return null;
    const angles=r[h].match(/-?\d+(?:\.\d+)?/g)||[], fov=parseFloat(r[f]);if(angles.length<2||!Number.isFinite(fov))return null;
    const a=Number(angles[0]),b=Number(angles[1]);return Number.isFinite(a)&&Number.isFinite(b)&&fov>0&&fov<180?{heading:a,pitch:b,fov}:null;
}
function draw(now){requestAnimationFrame(draw);if(now-lastDraw<90)return;lastDraw=now;const width=canvas.clientWidth,height=canvas.clientHeight;if(!width||!height||!config)return;
    const ratio=Math.min(window.devicePixelRatio||1,2);if(canvas.width!==Math.round(width*ratio)||canvas.height!==Math.round(height*ratio)){canvas.width=Math.round(width*ratio);canvas.height=Math.round(height*ratio);}ctx.setTransform(ratio,0,0,ratio,0,0);ctx.clearRect(0,0,width,height);ctx.fillStyle='#142522';ctx.fillRect(0,0,width,height);
    const seconds=currentSeconds(), time=baseTime+seconds*1000;const visible=Number.isFinite(time)?pointsAt(time):[];
    el('aa-clock').textContent=Number.isFinite(time)?new Date(time).toISOString()+' · '+seconds.toFixed(2)+' s · '+visible.length+' synchronized':'No matched recording time';
    const center=config.center;let extent=1500;
    if(!cityMode)for(const a of visible)extent=Math.max(extent,Math.hypot(a.p[0]-center[0],a.p[1]-center[1]),Math.abs(a.p[2]-center[2]));
    const scale=Math.min(width,height)*.40/extent*Math.pow(10,+el('aa-zoom').value/50);const yaw=+el('aa-yaw').value*Math.PI/180,pitch=+el('aa-pitch').value*Math.PI/180;
    const co=Math.cos(yaw),si=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
    const project=p=>{const e=p[0]-center[0],n=p[1]-center[1],z=p[2];const x=co*e-si*n,y=si*e+co*n;return [width/2+scale*x,height*.61+scale*(sp*y-cp*z)];};
    const line=(a,b,color,w=1,dash=[])=>{const x=project(a),y=project(b);ctx.strokeStyle=color;ctx.lineWidth=w;ctx.setLineDash(dash);ctx.beginPath();ctx.moveTo(...x);ctx.lineTo(...y);ctx.stroke();ctx.setLineDash([]);};
    const dot=(p,color,size=4)=>{const q=project(p);ctx.fillStyle=color;ctx.beginPath();ctx.arc(q[0],q[1],size,0,Math.PI*2);ctx.fill();return q;};
    const text=(s,x,y,color='#d7e8e1')=>{ctx.font='11px system-ui';ctx.fillStyle=color;ctx.fillText(s,x,y);};
    const grid=Math.pow(10,Math.floor(Math.log10(extent/2))),bound=grid*Math.ceil(extent/grid);
    for(let j=-bound;j<=bound;j+=grid){line([center[0]+j,center[1]-bound,0],[center[0]+j,center[1]+bound,0],'#29413a');line([center[0]-bound,center[1]+j,0],[center[0]+bound,center[1]+j,0],'#29413a');}
    // City wireframe (identical model coordinates, no invented building detail).
    for(const p of config.buildings){const n=p.length/2;for(let i=0;i<n;i++){const j=(i+1)%n;line(p[i],p[j],'#49675e',.65);line(p[i+n],p[j+n],'#8aa99b',.75);line(p[i],p[i+n],'#587a6d',.65);}}
    const c=dot(center,'#f6c75a',4);text('Reference camera',c[0]+8,c[1]-6,'#f6c75a');
    const camera=selectedCamera();if(camera){const reach=extent*.48;const ray=(a,b)=>{const h=a*Math.PI/180,p=b*Math.PI/180;return [center[0]+reach*Math.cos(p)*Math.sin(h),center[1]+reach*Math.cos(p)*Math.cos(h),center[2]+reach*Math.sin(p)];};const end=ray(camera.heading,camera.pitch);line(center,end,'#f6c75a',1.7);line(center,ray(camera.heading-camera.fov/2,camera.pitch),'#e7ba59',.9,[5,5]);line(center,ray(camera.heading+camera.fov/2,camera.pitch),'#e7ba59',.9,[5,5]);const q=project(end);text('Estimated view '+camera.heading.toFixed(1)+'°',q[0]+3,q[1]-5,'#f6c75a');}

    const north=[center[0],center[1]+grid,0];line([center[0],center[1],0],north,'#9dd5ab',1.7);const nn=project(north);text('N',nn[0]+3,nn[1]-3,'#9dd5ab');
    for(const {id,p,track} of visible){let last=null;for(let d=20;d>=0;d-=.5){const prev=trackAt(track,time-d*1000);if(prev&&prev.length>=3&&prev.every(Number.isFinite)){if(last)line(last,prev,'#55cfc5',1.8);last=prev;}else last=null;}
        line([p[0],p[1],0],p,'#83aea7',.8,[3,4]);const q=dot(p,'#6ee7dc',sel.value?5:3.5);if(sel.value||visible.length<=18)text(id+' · '+(p[2]/1000).toFixed(1)+' km rel.',q[0]+6,q[1]-5,'#ddfff8');}
    ctx.fillStyle='#142522dd';ctx.fillRect(8,8,245,43);text('Recorded flight paths · '+visible.length+' visible in time',16,25);text('Grid '+(grid>=1000?grid/1000+' km':grid+' m')+' · '+(cityMode?'city close-up':'fit to aircraft'),16,42,'#9ebcb1');
    if(!visible.length)text('No synchronized aircraft for this frame.',16,height-14,'#f1c775');
}
requestAnimationFrame(draw);
