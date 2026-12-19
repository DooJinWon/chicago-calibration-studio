import json
import math

import cv2
import numpy as np
from scipy.optimize import least_squares

from building_search import crop_bounds, exterior_jpeg, suggested_crop
from local_vision import ask


def rotation(heading,pitch,roll=0):

    h,p,r=np.radians([heading,pitch,roll])

    right=np.array([np.cos(h),-np.sin(h),0])

    forward=np.array([
        np.sin(h)*np.cos(p),
        np.cos(h)*np.cos(p),
        np.sin(p)
    ])

    down=np.cross(forward,right)

    R=np.vstack([right,down,forward])

    roll_matrix=np.array([
        [np.cos(r),np.sin(r),0],
        [-np.sin(r),np.cos(r),0],
        [0,0,1]
    ])

    return roll_matrix@R


def catalog(records):

    result={}

    for i,b in enumerate(records):

        points=np.asarray(
            b.get("points",[]),dtype=float
        )

        if len(points)<6 or len(points)%2:
            continue

        tags=b.get("tags") or {}

        if not isinstance(tags,dict):
            tags={}

        name=b.get("name") or tags.get("name") or ""

        result[f"B{i:03d}"]={
            "name":str(name),
            "points":points
        }

    return result


def atlas(buildings,center):

    W,H=600,330

    sheet=np.zeros((H*2,W*4,3),np.uint8)

    shown=set()

    for i,heading in enumerate(range(0,360,45)):

        panel=np.full((H,W,3),(22,30,43),np.uint8)

        R=rotation(heading,-7)

        f=W/2

        objects=[]

        for key,b in buildings.items():

            points=b["points"]

            q=(points-center)@R.T

            if np.any(q[:,2]<=3):
                continue

            uv=q[:,:2]/q[:,2:]

            uv=uv*f+np.array([W/2,H/2])

            low=uv.min(0)
            high=uv.max(0)

            if (
                high[0]<0 or low[0]>W or
                high[1]<0 or low[1]>H
            ):
                continue

            area=np.prod(
                np.maximum(
                    np.minimum(high,[W,H])-
                    np.maximum(low,[0,0]),0
                )
            )

            if area<150:
                continue

            objects.append((
                float(q[:,2].mean()),
                key,
                uv,
                area
            ))

        for z,key,uv,area in sorted(
            objects,
            key=lambda x:x[0],
            reverse=True
        ):

            hull=cv2.convexHull(
                np.clip(
                    np.round(uv),
                    -10000,10000
                ).astype(np.int32)
            )

            cv2.fillConvexPoly(
                panel,hull,(65,83,105)
            )

            cv2.polylines(
                panel,[hull],True,(125,154,180),1
            )

        labelled=[]

        for z,key,uv,area in sorted(
            objects,key=lambda x:x[3],reverse=True
        ):

            x,y=uv.mean(0).astype(int)

            if not (10<x<W-60 and 35<y<H-10):
                continue

            if any(
                abs(x-a)<60 and abs(y-b)<24
                for a,b in labelled
            ):
                continue

            labelled.append((x,y))
            shown.add(key)

            cv2.putText(
                panel,key,(x,y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,(100,245,255),1,cv2.LINE_AA
            )

            if len(labelled)>=12:
                break

        cv2.putText(
            panel,f"HEADING {heading} DEG",
            (12,24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,(240,240,240),2
        )

        row,col=divmod(i,4)

        sheet[
            row*H:(row+1)*H,
            col*W:(col+1)*W
        ]=panel

    return sheet,shown


def jpeg_bytes(image):

    ok,data=cv2.imencode(
        ".jpg",image,
        [cv2.IMWRITE_JPEG_QUALITY,90]
    )

    if not ok:
        raise ValueError("Image encoding failed.")

    return data.tobytes()


def bbox_project(points,parameters,K,D):

    C=np.asarray(parameters[:3])

    R=rotation(*parameters[3:6])

    q=(points-C)@R.T

    if np.any(q[:,2]<1):
        return None

    r,_=cv2.Rodrigues(R)

    uv,_=cv2.projectPoints(
        points,r,-R@C,K,D
    )

    uv=uv.reshape(-1,2)

    return np.concatenate([
        uv.min(0),
        uv.max(0)
    ])


def fit_pose(observations,buildings,center,K,D):

    observations=[
        o for o in observations
        if o["map_id"] in buildings
        and o["complete_outline"]
    ]

    ids=list(dict.fromkeys(
        o["map_id"] for o in observations
    ))

    if len(ids)<3:
        return {
            "status":"insufficient_semantic_geometry",
            "identified_buildings":len(ids),
            "message":"At least three distinct, sufficiently visible building outlines are required."
        }

    holdout=ids[-1] if len(ids)>=4 else None

    train=[
        o for o in observations
        if o["map_id"]!=holdout
    ]

    test=[
        o for o in observations
        if o["map_id"]==holdout
    ]

    def errors(params,items):

        result=[]

        for o in items:

            points=buildings[o["map_id"]]["points"]

            if o["extent"]=="roof":
                points=points[len(points)//2:]

            pred=bbox_project(points,params,K,D)

            if pred is None:
                result.extend([2500.0]*4)
            else:
                result.extend(
                    pred-np.asarray(o["bbox_px"])
                )

        return np.asarray(result)

    def objective(params):

        e=errors(params,train)

        prior=(params[:3]-center)/20*5

        return np.concatenate([e,prior])

    candidates=[]

    for heading in range(0,360,45):

        x0=np.array([
            *center,heading,-7,0
        ],dtype=float)

        low=np.array([
            *(center-40),
            heading-50,-45,-30
        ])

        high=np.array([
            *(center+40),
            heading+50,35,30
        ])

        try:

            opt=least_squares(
                objective,x0,
                bounds=(low,high),
                loss="soft_l1",
                f_scale=20,
                max_nfev=180,
                x_scale=[10,10,10,20,15,10]
            )

            if np.isfinite(opt.x).all():
                candidates.append(opt.x)

        except Exception:
            continue

    if not candidates:
        return {"status":"semantic_pose_fit_failed"}

    best=min(
        candidates,
        key=lambda p:np.mean(errors(p,train)**2)
    )

    train_rms=float(
        np.sqrt(np.mean(errors(best,train)**2))
    )

    test_rms=(
        float(np.sqrt(np.mean(errors(best,test)**2)))
        if test else None
    )

    distance=float(
        np.linalg.norm(best[:3]-center)
    )

    accepted=(
        test_rms is not None and
        train_rms<=20 and
        test_rms<=20 and
        distance<=40
    )

    R=rotation(*best[3:6])
    T=-R@best[:3]

    return {
        "status":(
            "semantic_geometric_candidate"
            if accepted else
            "unverified_semantic_pose"
        ),
        "camera_center_enu_m":best[:3].tolist(),
        "heading_deg":float(best[3]%360),
        "pitch_deg":float(best[4]),
        "roll_deg":float(best[5]),
        "distance_from_reference_m":distance,
        "training_rms_px":train_rms,
        "holdout_rms_px":test_rms,
        "identified_buildings":len(ids),
        "holdout_building":holdout,
        "accepted":accepted,
        "R":R.tolist(),
        "T":T.tolist(),
        "absolute_accuracy_verified":False
    }


def semantic_analyze(data, photos, records, center, state):
    if state["K"] is None:
        raise ValueError("Calibrate cameras first.")
    name = data.get("photo")
    if name not in photos:
        raise ValueError("Select a known photograph.")
    photo = photos[name]
    box = crop_bounds(photo, data.get("crop") or suggested_crop(name, photo))
    x1, y1, x2, y2 = box
    buildings = catalog(records)
    views, visible_ids = atlas(buildings, np.asarray(center))

    names={
        key:buildings[key]["name"]
        for key in sorted(visible_ids)
        if buildings[key]["name"]
    }

    prompt=f"""
The first image is an exterior photograph crop.
The second image is a labeled 3D map atlas rendered
from the approximate same Chicago reference location.

Identify corresponding buildings by their actual map IDs
(B000, B001, etc.) using geometry, appearance and context.

Known names associated with labeled map buildings:
{json.dumps(names)}

Do not invent a building identity.
If no reliable correspondence exists, return no buildings.

Return JSON only:
{{
  "heading_hint_deg": null,
  "buildings": [
    {{
      "map_id": "B000",
      "name_hypothesis": "",
      "evidence": "",
      "bbox": [left, top, right, bottom],
      "extent": "roof",
      "complete_outline": false
    }}
  ]
}}

Bounding boxes use normalized coordinates from 0 to 1000
within the FIRST image.

extent must be "roof" or "full".
complete_outline must be true ONLY when the entire
corresponding extent is clearly visible and not clipped
by the image, window frame, or indoor objects.

Provide only reliable candidate matches.
"""

    parsed = ask(prompt, [exterior_jpeg(photo, box), jpeg_bytes(views)])
    candidates = parsed.get("buildings")
    if not isinstance(candidates, list):
        raise ValueError("The local model did not return a list of map candidates.")

    observations=[]

    for b in candidates[:30]:
        if not isinstance(b, dict):
            continue
        key=b.get("map_id")

        if not isinstance(key, str) or key not in visible_ids:
            continue

        try:
            q=np.asarray(b["bbox"],dtype=float)
        except Exception:
            continue

        if (
            q.shape!=(4,) or
            not np.isfinite(q).all() or
            np.any(q<0) or np.any(q>1000) or
            q[2]<=q[0] or q[3]<=q[1]
        ):
            continue

        extent=b.get("extent")

        if extent not in ("roof","full"):
            continue

        px=[
            x1+q[0]*(x2-x1)/1000,
            y1+q[1]*(y2-y1)/1000,
            x1+q[2]*(x2-x1)/1000,
            y1+q[3]*(y2-y1)/1000
        ]

        observations.append({
            "map_id":key,
            "name_hypothesis":b.get("name_hypothesis",""),
            "evidence":b.get("evidence",""),
            "bbox_px":px,
            "extent":extent,
            "complete_outline":b.get("complete_outline") is True
        })

    stored=state.setdefault("semantic_observations",{})

    current=stored.setdefault(data["photo"],{})

    for o in observations:
        current[o["map_id"]]=o

    accumulated=list(current.values())

    solution=fit_pose(
        accumulated,buildings,
        np.asarray(center),
        state["K"],state["D"]
    )

    if (
        solution.get("accepted") and
        photo["pattern"]==[14,7]
    ):

        state["global_poses"][data["photo"]]=(
            np.asarray(solution["R"]),
            np.asarray(solution["T"])
        )

    return {
        "status":"semantic_analysis_completed",
        "photo":data["photo"],
        "heading_hint_deg":parsed.get("heading_hint_deg"),
        "building_candidates":accumulated,
        "pose_search":solution,
        "warning":"Local vision suggestions require independent geometric checks."
    }
