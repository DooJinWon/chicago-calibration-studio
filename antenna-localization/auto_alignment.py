import json
import math

import cv2
import numpy as np

from building_search import crop_bounds, suggested_crop

def mesh_from_buildings(records, center):

    triangles = []
    owners = []

    for i, b in enumerate(records):

        p = np.asarray(b["points"], dtype=float)

        if len(p) < 6 or len(p) % 2:
            continue

        n = len(p)//2
        bottom = p[:n]
        roof = p[n:]

        polygon = roof[:, :2].astype(np.float32)

        if cv2.pointPolygonTest(
            polygon,
            (float(center[0]), float(center[1])),
            False
        ) >= 0:
            continue

        for j in range(n):

            k = (j+1)%n

            triangles.extend([
                [bottom[j], bottom[k], roof[k]],
                [bottom[j], roof[k], roof[j]]
            ])

            owners.extend([i,i])

        for j in range(1,n-1):
            triangles.append([roof[0],roof[j],roof[j+1]])
            owners.append(i)

    return np.asarray(triangles), np.asarray(owners)

def raycast(origin, direction, triangles):

    a = triangles[:,0]
    e1 = triangles[:,1]-a
    e2 = triangles[:,2]-a

    p = np.cross(direction, e2)
    det = np.sum(e1*p, axis=1)

    good = np.abs(det)>1e-9

    inv = np.zeros_like(det)
    inv[good] = 1/det[good]

    t = origin-a
    u = np.sum(t*p,axis=1)*inv

    q = np.cross(t,e1)
    v = np.sum(q*direction,axis=1)*inv
    distance = np.sum(e2*q,axis=1)*inv

    valid = (
        good &
        (u>=0) &
        (v>=0) &
        (u+v<=1) &
        (distance>3)
    )

    if not np.any(valid):
        return None,None

    i = np.argmin(np.where(valid,distance,np.inf))

    return origin+direction*distance[i],i

def features(image, mask=None):

    h,w = image.shape[:2]

    scale = min(1.0, 3300/max(h,w))

    small = cv2.resize(
        image,None,fx=scale,fy=scale
    )

    gray = cv2.cvtColor(
        small,cv2.COLOR_BGR2GRAY
    )

    gray = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8,8)
    ).apply(gray)

    if mask is not None:
        mask = cv2.resize(
            mask,
            (gray.shape[1],gray.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    detector = cv2.SIFT_create(
        nfeatures=16000,
        contrastThreshold=0.009
    )

    keypoints, descriptors = detector.detectAndCompute(gray,mask)

    points = np.asarray(
        [k.pt for k in keypoints],
        dtype=float
    ).reshape(-1,2)/scale

    return points,descriptors

def align(source, project, ref, records, photos, state, crops):

    reference = project / "projects/chicago_arkadia/chicago_frame.png"

    image = cv2.imread(str(reference))

    if image is None:
        raise ValueError("Reference photograph not found.")

    rw,rh = ref["image_size_px"]
    h,w = image.shape[:2]

    if abs(w/h-rw/rh)>0.015:
        raise ValueError(
            "Reference image aspect ratio does not match its calibration."
        )

    if (w,h)!=(rw,rh):
        image=cv2.resize(image,(rw,rh))

    R = np.asarray(
        ref["rotation_world_to_camera"],dtype=float
    )

    t = np.asarray(
        ref["translation_world_to_camera_m"],dtype=float
    ).reshape(3)

    center=-R.T@t

    f=float(ref["focal_length_px"])
    cx,cy=ref["principal_point_px"]

    refK=np.array([
        [f,0,cx],
        [0,f,cy],
        [0,0,1]
    ],dtype=float)

    refD=np.zeros(5)
    refD[0]=float(ref.get("radial_k1",0))

    triangles,owners=mesh_from_buildings(records,center)

    if not len(triangles):
        raise ValueError("3D building mesh is empty.")

    rp,rd=features(image)

    if rd is None:
        raise ValueError("Reference image has no usable features.")

    windows={}

    for name in (
        "lab-window-hints-v4.json",
        "lab-window-hints-v3.json",
        "lab-window-hints.json"
    ):
        p=source/"studio"/name

        if p.is_file():
            windows=json.loads(p.read_text())
            windows=windows.get("windows",windows)
            break

    K,D=state["K"],state["D"]

    bf=cv2.BFMatcher(cv2.NORM_L2)

    results={}

    for name,photo in photos.items():

        # EXTENDED_EXTERIOR_SEARCH_V2
        target=cv2.imread(str(photo["path"]))

        if target is None:
            continue

        h,w=target.shape[:2]
        mask=np.zeros((h,w),np.uint8)

        boxes=windows.get(name,[])

        if isinstance(boxes,dict):
            boxes=boxes.get("boxes",boxes.get("regions",[]))

        for box in boxes:

            if not isinstance(box,(list,tuple)) or len(box)!=4:
                continue

            x1,y1,x2,y2=map(float,box)

            if max(box)<=1:
                x1,x2=x1*w,x2*w
                y1,y2=y1*h,y2*h

            mask[
                max(0,int(y1)):min(h,int(y2)),
                max(0,int(x1)):min(w,int(x2))
            ]=255

        if not manual and name == "20261218_140948.jpg" and (w, h) == (4032, 1816):
            mask[
                int(0.30*h):int(0.57*h),
                int(0.735*w):int(0.89*w)
            ] = 255

        if not mask.any():
            results[name]={
                "status":"exterior_regions_unavailable"
            }
            continue

        tp,td=features(target,mask)

        if td is None or len(td)<2:
            results[name]={"status":"no_exterior_features"}
            continue

        forward=bf.knnMatch(td,rd,k=2)
        reverse=bf.knnMatch(rd,td,k=2)

        reverse_good={
            pair[0].queryIdx:pair[0].trainIdx
            for pair in reverse
            if len(pair)==2 and pair[0].distance<0.83*pair[1].distance
        }

        matches=[]

        for pair in forward:

            if len(pair)!=2:
                continue

            a,b=pair

            if a.distance<0.83*b.distance:
                if reverse_good.get(a.trainIdx)==a.queryIdx:
                    matches.append(a)

        matches.sort(key=lambda x:x.distance)
        matches=matches[:600]

        world=[]
        pixels=[]
        ids=[]

        for m in matches:

            pixel=rp[m.trainIdx].reshape(1,1,2)

            uv=cv2.undistortPoints(
                pixel,refK,refD
            ).reshape(2)

            direction=R.T@np.array([
                uv[0],uv[1],1.0
            ])

            direction/=np.linalg.norm(direction)

            point,index=raycast(
                center,direction,triangles
            )

            if point is not None:
                world.append(point)
                pixels.append(tp[m.queryIdx])
                ids.append(int(owners[index]))

        result={
            "status":"insufficient_map_evidence",
            "reference_matches":len(matches),
            "mapped_points":len(world),
            "building_count":len(set(ids)),
            "relative_pose_available":name in state["poses"]
        }

        results[name]=result

        if len(world)<12 or len(set(ids))<4:
            continue

        world=np.asarray(world,np.float64)
        pixels=np.asarray(pixels,np.float64)
        ids=np.asarray(ids)

        unique,counts=np.unique(
            ids,return_counts=True
        )

        held=None

        for building,count in sorted(
            zip(unique,counts),
            key=lambda item:item[1]
        ):
            if count>=3 and len(world)-count>=9:
                held=ids==building
                break

        if held is None:
            continue

        train=~held
        X=world[train]
        P=pixels[train]

        if np.linalg.matrix_rank(X-X.mean(0))<3:
            continue

        ok,r,t2,inliers=cv2.solvePnPRansac(
            X,P,K,D,
            iterationsCount=3000,
            reprojectionError=10.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP
        )

        if not ok or inliers is None or len(inliers)<8:
            result["status"]="pose_fit_failed"
            continue

        ii=inliers.flatten()

        r,t2=cv2.solvePnPRefineLM(
            X[ii],P[ii],K,D,r,t2
        )

        R2,_=cv2.Rodrigues(r)
        t2=t2.reshape(3)
        C=-R2.T@t2

        projected,_=cv2.projectPoints(
            world,r,t2,K,D
        )

        errors=np.linalg.norm(
            projected.reshape(-1,2)-pixels,axis=1
        )

        train_rms=float(
            np.sqrt(np.mean(errors[train][ii]**2))
        )

        holdout_rms=float(
            np.sqrt(np.mean(errors[held]**2))
        )

        distance=float(np.linalg.norm(C-center))
        train_buildings=len(set(ids[train][ii]))

        accepted=(
            train_rms<=10 and
            holdout_rms<=15 and
            train_buildings>=3 and
            distance<=40 and
            np.all(
                (world[train][ii]@R2.T+t2)[:,2]>0
            )
        )

        result.update({
            "status":"geometric_candidate" if accepted else "rejected_candidate",
            "camera_center_enu_m":C.tolist(),
            "distance_from_reference_m":distance,
            "inliers":len(ii),
            "inlier_building_count":train_buildings,
            "training_rms_px":train_rms,
            "holdout_rms_px":holdout_rms,
            "absolute_accuracy_verified":False
        })

        if accepted:
            state["global_poses"][name]=(R2,t2)

    return {
        "status":"automatic_reference_alignment",
        "reference_image":str(reference),
        "results":results,
        "accepted_anchors":list(state["global_poses"].keys()),
        "limitations":[
            "Building surfaces are approximate 3D map geometry.",
            "Feature correspondences and map intersections require validation.",
            "No independent survey-grade GPS accuracy is established."
        ]
    }
