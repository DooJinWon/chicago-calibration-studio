"""Use the visible skyline to initialize independent Chicago pose searches."""
import csv
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from benchmark_west_roofs import coarse, fit_rotation
from benchmark_west_roofs_v2 import main


def observed_skyline(image):
    import torch
    from building_segmentation import load_model

    height,width = image.shape[:2]
    processor, model = load_model()
    labels = [int(key) for key,value in model.config.id2label.items() if value.lower() == "sky"]
    if not labels:
        raise ValueError("The cached segmentation model has no sky label.")
    rgb = cv.cvtColor(image,cv.COLOR_BGR2RGB)
    inputs = processor(images=rgb,return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
        prediction = torch.nn.functional.interpolate(logits,size=(height,width),
                                                     mode="bilinear",align_corners=False)
    is_sky = np.isin(prediction.argmax(dim=1)[0].cpu().numpy(),labels).astype(np.uint8)
    count, regions, stats, _ = cv.connectedComponentsWithStats(is_sky,connectivity=8)
    top = np.unique(regions[:max(2,height//25)])
    top = top[top != 0]
    if count <= 1 or not len(top):
        raise ValueError("No sky region near the top of the image.")
    sky = regions == top[np.argmax(stats[top,cv.CC_STAT_AREA])]
    y = np.where(sky,np.arange(height)[:,None],-1).max(axis=0)
    valid = (y >= 5) & (y <= height-8)
    valid[:width//25] = False
    valid[-width//25:] = False
    if valid.sum() < width*.55:
        raise ValueError("Too little usable skyline.")
    return y, valid


def angular_roofline(roofs, center):
    # The upper envelope of the training roofs. A ground-level horizon
    # approximates buildings too far away to appear in the local map.
    steps = np.linspace(0,1,80)
    samples = roofs[:,:1] + steps[None,:,None]*(roofs[:,1:] - roofs[:,:1])
    rays = samples.reshape(-1,3) - center
    distance = np.hypot(rays[:,0],rays[:,1])
    rays = rays[distance >= 5]
    azimuth = np.arctan2(rays[:,0],rays[:,1]) % (2*np.pi)
    elevation = np.arctan2(rays[:,2],np.hypot(rays[:,0],rays[:,1]))
    size = 8192
    grid = np.zeros(size)
    np.maximum.at(grid,np.rint(azimuth*size/(2*np.pi)).astype(int)%size,elevation)
    grid = np.maximum.reduce((np.roll(grid,1),grid,np.roll(grid,-1)))
    azimuth = np.arange(size)*2*np.pi/size
    return np.column_stack((np.sin(azimuth)*np.cos(grid),
                            np.cos(azimuth)*np.cos(grid),np.sin(grid)))


def draw_profile(image, path, y, valid, predicted=None, caption=""):
    overlay = image.copy()
    x = np.arange(len(y))
    for values, mask, color in ((y,valid,(50,205,255)),(predicted,valid,(255,195,35))):
        if values is None:
            continue
        points = np.column_stack((x,np.rint(np.where(np.isfinite(values),values,-1))))
        for j in np.flatnonzero(mask & np.isfinite(values)):
            cv.circle(overlay,tuple(points[j].astype(int)),1,color,-1)
    cv.putText(overlay,caption,(9,20),cv.FONT_HERSHEY_SIMPLEX,.47,(18,18,18),3,cv.LINE_AA)
    cv.putText(overlay,caption,(9,20),cv.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv.LINE_AA)
    cv.imwrite(str(path),overlay)


class SkylineInitializer:
    def __init__(self):
        self.rays = None

    def __call__(self, photo, roofs, center, out):
        width = 480
        height = round(photo.shape[0]*width/photo.shape[1])
        thumbnail = cv.resize(photo,(width,height),interpolation=cv.INTER_AREA)
        try:
            y, valid = observed_skyline(thumbnail)
        except (ImportError,OSError,ValueError,RuntimeError) as error:
            (out/"skyline_unavailable.txt").write_text(str(error)+"\n")
            return coarse(photo,roofs,center,count=3), "3d_coarse_skyline_unavailable"
        draw_profile(thumbnail,out/"observed_skyline.jpg",y,valid,caption="Observed sky boundary")
        if self.rays is None:
            self.rays = angular_roofline(roofs,center)

        def predict(yaw,pitch,roll,fov):
            angle = np.deg2rad(roll)
            orientation = np.array([[np.cos(angle),np.sin(angle),0],
                                    [-np.sin(angle),np.cos(angle),0],[0,0,1]]) @ fit_rotation(yaw,pitch)
            focal = width/(2*np.tan(np.deg2rad(fov/2)))
            cam = self.rays @ orientation.T
            cam = cam[cam[:,2] > .12]
            px = focal*cam[:,:2]/cam[:,2,None]+[width/2,height/2]
            cols = np.rint(px[:,0]).astype(int)
            inside = (cols >= 0) & (cols < width)
            profile = np.full(width,np.inf)
            np.minimum.at(profile,cols[inside],px[inside,1])
            usable = np.isfinite(profile)
            if usable.any():
                profile = np.interp(np.arange(width),np.flatnonzero(usable),profile[usable])
            return profile, orientation, focal

        horizon = np.percentile(y[valid],75)
        # Reward agreement especially at tall silhouette peaks. Limit the
        # influence of mistaken masks and incomplete geometry.
        weights = 1+1.5*np.clip((horizon-y)/(height*.24),0,1)
        def score(yaw,pitch,roll,fov):
            skyline,_,_ = predict(yaw,pitch,roll,fov)
            residual = np.minimum(np.abs(skyline[valid]-y[valid]),height*.35)
            return float(np.average(residual,weights=weights[valid]))

        coarse_options = sorted((score(a,b,r,f), a,b,r,f)
                                for a in range(0,360,6) for b in (-12,-6,0,6,12)
                                for r in (-4,0,4) for f in (56,70,84))
        centers = []
        for candidate in coarse_options:
            if all(abs((candidate[1]-old[1]+180)%360-180) >= 15 for old in centers):
                centers.append(candidate)
            if len(centers) == 7:
                break
        refined = sorted((score(a+da,b+db,r+dr,f+df),a+da,b+db,r+dr,f+df)
                         for _,a,b,r,f in centers for da in (-3,0,3) for db in (-2,0,2)
                         for dr in (-2,0,2) for df in (-4,0,4))
        results, bearings, rows = [],[],[]
        for error,a,b,r,f in refined:
            if any(abs((a-old+180)%360-180) < 13 for old in bearings):
                continue
            profile, rotation, focal = predict(a,b,r,f)
            bearings.append(a)
            results.append((rotation,focal*photo.shape[1]/width))
            rows.append(dict(seed=len(results),heading_deg=a%360,pitch_deg=b,roll_deg=r,
                             hfov_deg=f,skyline_loss_px_at_480=round(error,2)))
            draw_profile(thumbnail,out/f"skyline_seed_{len(results):02}.jpg",y,valid,profile,
                         caption=f"{a%360} deg  |  amber: photo  cyan: 3D")
            if len(results) == 3:
                break
        with (out/"skyline_hypotheses.csv").open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return results, "skyline_3d"


if __name__ == "__main__":
    main(seed_estimator=SkylineInitializer())
