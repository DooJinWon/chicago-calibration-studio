"""Review map roof corners in one photo, with leave-one-building-out pose checks."""
import argparse
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from benchmark_west_roofs import heading, read_json, summarize_pose
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

PAGE = Path(__file__).with_name("review_roof_landmarks.html")


def encode_image(image):
    ok, data = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 91])
    if not ok:
        raise ValueError("Could not encode a preview.")
    return data.tobytes()


def project(world, pose, center, principal):
    rotation, focal = pose
    local = (np.asarray(world) - center) @ rotation.T
    return local[..., :2] * focal / np.maximum(local[..., 2, None], 1.) + principal, local[..., 2]


def webmercator(lat, lon):
    return np.column_stack((6378137*np.deg2rad(lon),
                            6378137*np.arcsinh(np.tan(np.deg2rad(lat)))))


def build_roofs(records, pose, center, principal, extent, aerial_size, photo_size):
    grouped = defaultdict(list)
    for row in records:
        if row["source"] != "Default estimate":
            grouped[str(row["building_id"])].append(row)
    buildings = []
    all_points = {}
    for ident, edges in grouped.items():
        vertices = {}
        neighbors = defaultdict(set)
        connections = []
        for edge in edges:
            a, b = [tuple(np.round(edge[f"{end}_enu_m"],3)) for end in ("start","end")]
            if a == b:
                continue
            for vertex,end in ((a,"start"),(b,"end")):
                vertices[vertex] = edge[f"{end}_lat_lon"]
            neighbors[a].add(b)
            neighbors[b].add(a)
            connections.append((a,b))
        if not vertices:
            continue
        keys = list(vertices)
        world = np.array(keys)
        lat, lon = np.array(list(vertices.values())).T
        mercator = webmercator(lat,lon)
        aw,ah = aerial_size
        aerial = np.column_stack(((mercator[:,0]-extent["xmin"])*aw/(extent["xmax"]-extent["xmin"]),
                                  (extent["ymax"]-mercator[:,1])*ah/(extent["ymax"]-extent["ymin"])))
        uv, depth = project(world,pose,center,principal)
        fw,fh = photo_size
        in_photo = ((depth > 15) & (uv[:,0] >= -32) & (uv[:,0] < fw+32)
                    & (uv[:,1] >= -32) & (uv[:,1] < fh+32))
        in_map = (aerial[:,0] >= 0) & (aerial[:,0] < aw) & (aerial[:,1] >= 0) & (aerial[:,1] < ah)
        roof = []
        for index, vertex in enumerate(keys):
            choices = sorted(neighbors[vertex])
            if len(choices) != 2 or not (in_photo[index] and in_map[index]):
                continue
            delta = np.asarray(choices)[:,:2] - world[index,:2]
            norms = np.linalg.norm(delta,axis=1)
            if min(norms) < 3. or abs(np.dot(delta[0],delta[1])/norms.prod()) > np.cos(np.deg2rad(24)):
                continue
            key = f"{ident}:{index+1}"
            point = dict(id=key,building=ident, label=f"C{index+1}", world=world[index].tolist(),
                         map_xy=aerial[index].tolist(), initial_xy=uv[index].tolist(),
                         lat_lon=[float(lat[index]),float(lon[index])])
            roof.append(point)
            all_points[key] = point
        if not roof:
            continue
        idx = {key:i for i,key in enumerate(keys)}
        segments = [[aerial[idx[a]].tolist(),aerial[idx[b]].tolist()] for a,b in connections]
        width = float(np.ptp(uv[in_photo,0]))
        buildings.append(dict(id=ident,name=edges[0]["building_name"],source=edges[0]["source"],
                              radius=width, corners=roof, map_lines=segments))
    return sorted(buildings,key=lambda a:-a["radius"]), all_points


def score(world, seen, pose, center, principal):
    projected, depth = project(world,pose,center,principal)
    if np.min(depth) <= 1:
        raise ValueError("A landmark is behind the camera.")
    return np.linalg.norm(projected-seen,axis=1), projected


def optimize(world, seen, groups, initial, center, principal):
    rotation, focal = initial
    if len(world) < 6 or len(set(groups)) < 3:
        raise ValueError("Each fit requires at least six corners from three buildings.")
    counts = {g:int(np.sum(groups == g)) for g in set(groups)}
    weights = 1/np.sqrt([counts[g] for g in groups])
    limit = np.array([np.deg2rad(5)]*3+[np.log(1.20)])

    def unpack(params):
        return Rotation.from_rotvec(params[:3]).as_matrix() @ rotation, focal*np.exp(params[3])

    def residual(params):
        uv, _ = project(world,unpack(params),center,principal)
        return ((uv-seen)*weights[:,None]).ravel()

    fit = least_squares(residual,np.zeros(4),bounds=(-limit,limit),
                        loss="soft_l1",f_scale=5,max_nfev=90)
    if not fit.success or np.any(fit.active_mask) or np.linalg.matrix_rank(fit.jac) < 4:
        raise ValueError("Pose fit did not converge to an unconstrained four-parameter solution.")
    return unpack(fit.x)


def rms(errors):
    return round(float(np.sqrt(np.mean(np.asarray(errors)**2))),3)


def evaluate(raw, catalog, pose, center, principal, width, height, original_heading):
    if not isinstance(raw,list) or not 1 <= len(raw) <= 100:
        raise ValueError("Add between one and 100 map corners.")
    ids = [a["id"] for a in raw]
    if len(set(ids)) != len(ids) or any(i not in catalog for i in ids):
        raise ValueError("Select unique corners from the map.")
    seen = np.asarray([a["pixel"] for a in raw],float)
    if (seen.shape != (len(ids),2) or not np.isfinite(seen).all()
            or np.any(seen < 0) or np.any(seen >= [width,height])):
        raise ValueError("Each image point must lie inside the photo.")
    groups = np.asarray([catalog[i]["building"] for i in ids])
    world = np.asarray([catalog[i]["world"] for i in ids])
    unique = sorted(set(groups))
    thirds = len(set(np.minimum(2,(seen[:,0]*3/width).astype(int))))
    if len(unique) < 4 or min(np.count_nonzero(groups == g) for g in unique) < 2:
        raise ValueError("Use at least four buildings and at least two corners per building.")
    if thirds < 3:
        raise ValueError("Add independently identified corners in the left, middle and right thirds.")
    base_err, base_px = score(world,seen,pose,center,principal)
    check_px = np.full(seen.shape,np.nan)
    check_err = np.full(len(ids),np.nan)
    folds = []
    for group in unique:
        test = groups == group
        fold = dict(building_id=group,points=int(test.sum()),baseline_rms_px=rms(base_err[test]))
        try:
            candidate = optimize(world[~test],seen[~test],groups[~test],pose,center,principal)
            check_err[test],check_px[test] = score(world[test],seen[test],candidate,center,principal)
            fold["refit_rms_px"] = rms(check_err[test])
        except ValueError as error:
            fold["status"] = str(error)
        folds.append(fold)
    valid = np.isfinite(check_err).all()
    baseline = rms(base_err)
    validation = rms(check_err) if valid else None
    status = ("lower_heldout_error" if validation < baseline else "no_heldout_improvement") if valid else "incomplete_heldout_fits"
    summary = dict(status=status,working_width_px=width,selected_points=len(ids),
                   buildings=len(unique),coverage_thirds=thirds,baseline_rms_px=baseline,
                   heldout_rms_px=validation,folds=folds)
    try:
        final = optimize(world,seen,groups,pose,center,principal)
    except ValueError:
        final = None
    summarize_pose(summary,"baseline",pose,original_heading)
    if final is not None:
        summarize_pose(summary,"all_points_diagnostic",final,original_heading)
    return summary, seen, base_px, check_px


def preview(image, seen, baseline, heldout):
    views = []
    for title,prediction in (("Original reference match",baseline),("Building held out in turn",heldout)):
        frame = image.copy()
        for xy, estimate in zip(seen,prediction):
            cv.circle(frame,tuple(np.rint(xy).astype(int)),6,(45,210,255),2,cv.LINE_AA)
            if np.isfinite(estimate).all() and np.abs(estimate).max() < 100000:
                cv.drawMarker(frame,tuple(np.rint(estimate).astype(int)),(255,220,35),cv.MARKER_CROSS,15,2)
        cv.putText(frame,title,(20,48),cv.FONT_HERSHEY_SIMPLEX,1.2,(0,0,0),5,cv.LINE_AA)
        cv.putText(frame,title,(20,48),cv.FONT_HERSHEY_SIMPLEX,1.2,(255,255,255),2,cv.LINE_AA)
        views.append(frame)
    return np.vstack(views)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("photo",type=Path)
    parser.add_argument("aerial_dir",type=Path)
    parser.add_argument("map_edges",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--port",type=int,default=8016)
    args = parser.parse_args()
    sys.path.insert(0,str(args.project.resolve()))
    from video_calibration import View, fit_relative_sample, reference_camera

    cv.setNumThreads(2)
    reference, model = reference_camera()
    original_rotation = np.asarray(model["rotation_world_to_camera"])
    original_heading = heading((original_rotation, model["focal_length_px"]))
    center = -original_rotation.T @ np.asarray(model["translation_world_to_camera_m"])
    photo = cv.imread(str(args.photo))
    aerial = cv.imread(str(args.aerial_dir/"aerial.jpg"))
    if photo is None or aerial is None:
        parser.error("The review photo or cached aerial image could not be read.")
    h,w = photo.shape[:2]
    photo = cv.resize(photo,(1920,round(1920*h/w)),interpolation=cv.INTER_AREA)
    height,width = photo.shape[:2]
    principal = np.array([width,height])/2
    match = None
    for fraction,seed in ((.5,13),(.35,7),(.4,42),(.25,13)):
        cv.setRNGSeed(seed)
        target = View(args.photo.name,"Video",photo,fraction,0)
        match = fit_relative_sample(target,{"frame_index":0,"time_from_clip_start_s":0.},reference,model)
        if match is not None:
            break
    if match is None:
        parser.error("This review requires a reliable direct match to the original Chicago photo. Use 090822.")
    pose = np.asarray(match["fit"]["rotation_world_to_camera"]),match["fit"]["focal_length_px"]
    meta = read_json(args.aerial_dir/"aerial.json")["extent"]
    if not {3857,102100,102113} & {meta["spatialReference"].get(k) for k in ("wkid","latestWkid")}:
        parser.error("The cached aerial image must be in Web Mercator.")
    buildings,catalog = build_roofs(read_json(args.map_edges),pose,center,principal,
                                   meta,aerial.shape[1::-1],(width,height))
    photo_bytes,aerial_bytes = encode_image(photo),encode_image(aerial)
    index = dict(buildings=buildings,photo_size=[width,height],aerial_size=list(aerial.shape[1::-1]),
                 filename=args.photo.name,heading=heading(pose),output=str(args.output))
    state = args.output/"reviewed_corners.json"

    class Server(BaseHTTPRequestHandler):
        def send(self,data,content_type,status=200):
            self.send_response(status)
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write(data)

        def json(self,document,status=200):
            self.send(json.dumps(document,allow_nan=False).encode(),"application/json",status)

        def do_GET(self):
            if self.path == "/":
                self.send(PAGE.read_bytes(),"text/html; charset=utf-8")
            elif self.path == "/catalog":
                self.json(index)
            elif self.path == "/photo":
                self.send(photo_bytes,"image/jpeg")
            elif self.path == "/aerial":
                self.send(aerial_bytes,"image/jpeg")
            elif self.path == "/marks":
                self.json(read_json(state) if state.exists() else [])
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path not in ("/marks","/evaluate"):
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length","0"))
                if not 1 <= length <= 100000:
                    raise ValueError("Invalid annotation size.")
                points = json.loads(self.rfile.read(length))
                if not isinstance(points,list):
                    raise ValueError("Expected a list of annotations.")
                if self.path == "/marks":
                    temp = state.with_suffix(".tmp")
                    temp.write_text(json.dumps(points,indent=2,allow_nan=False))
                    temp.replace(state)
                    self.json({"saved":len(points)})
                    return
                result,seen,baseline,heldout = evaluate(points,catalog,pose,center,principal,
                                                      width,height,original_heading)
                document = dict(result,photo=args.photo.name,annotations=[
                    dict(catalog[a["id"]],observed_px=a["pixel"]) for a in points])
                (args.output/"landmark_validation.json").write_text(json.dumps(document,indent=2,allow_nan=False))
                (args.output/"landmark_validation.jpg").write_bytes(
                    encode_image(preview(photo,seen,baseline,heldout)))
                self.json(result)
            except (ValueError,KeyError,TypeError) as error:
                self.json({"error":str(error)},400)

    with ThreadingHTTPServer(("127.0.0.1",args.port),Server) as server:
        print(f"Roof landmark review: http://127.0.0.1:{args.port}/",flush=True)
        print(f"Results: {args.output}",flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
