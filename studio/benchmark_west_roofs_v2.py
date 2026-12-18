"""Evaluate aerial-supported roofs before ordinary junction selection."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from benchmark_west_roofs import (
    coarse, covered_thirds, draw_checks, fit_pose, heading, observed_rows, read_json,
    reserve, residuals, run_match, step16_source, summarize_pose,
)


def same_roof_edge(edge, reference):
    # Building identity, height and line geometry must all agree. Overlap
    # rather than identical endpoints lets subdivided collinear map edges match.
    first, second = np.asarray(edge), np.asarray(reference)
    if np.abs(first[:, 2].mean() - second[:, 2].mean()) > 1.:
        return False
    p, q = first[:, :2], second[:, :2]
    v, u = p[1]-p[0], q[1]-q[0]
    length, width = np.linalg.norm(v), np.linalg.norm(u)
    if min(length, width) < 3:
        return False
    direction = v/length
    if abs(direction @ (u/width)) < np.cos(np.deg2rad(7)):
        return False
    displacement = q - p[0]
    if np.max(np.abs(displacement @ [-direction[1], direction[0]])) > 1.:
        return False
    along = displacement @ direction
    overlap = min(length, along.max()) - max(0, along.min())
    return overlap >= max(3., .75 * min(length, width))


class RoofAudit:
    def __init__(self, roofs, allowed):
        self.roofs = roofs
        self.allowed = allowed
        self.edges = []
        self.counts = {}

    def __call__(self, state):
        def ids(edge):
            if edge["kind"] != "roof" or not self.allowed(edge["building_id"]):
                return ()
            return tuple(i for i, candidate in self.roofs.get(str(edge["building_id"]), ())
                         if same_roof_edge(edge["world"], candidate))

        map_ids = {a["edge_id"]: ids(a) for a in state["model_edges"]}
        visible = [a for a in state["visible_edges"] if map_ids[a["edge_id"]]]
        self.counts = dict(
            aerial_reference_edges=len({i for rows in self.roofs.values() for i,_ in rows}),
            projected_map_candidates=len({i for indices in map_ids.values() for i in indices}),
            visible_aerial_candidates=len({i for a in visible for i in map_ids[a["edge_id"]]}),
        )
        options = []
        raw_ids = set()
        for edge in visible:
            candidates = state["match"](edge["projected"]) or []
            if candidates:
                raw_ids.update(map_ids[edge["edge_id"]])
            plausible = [m for m in candidates if m["overlap"] >= .70
                         and abs(m["offset_px"]) <= 12 and abs(m["angle_deg"]) <= 5]
            if not plausible:
                continue
            best = plausible[0]
            row = dict(edge, match=best)
            ambiguous = any(other["score"] >= best["score"]-.12
                            and not state["equivalent"](row, dict(edge,match=other))
                            for other in plausible[1:])
            if not ambiguous:
                options.append(row)
        self.counts["aerial_candidates_with_line_hypothesis"] = len(raw_ids)
        self.counts["aerial_unambiguous_fragments"] = len(options)

        # A strong candidate may keep its existing ordinary match, but
        # must not reassign a fragment already used for a different roof.
        used = dict(state["used_fragments"])
        seen = set()
        for row in sorted(options, key=lambda item:item["match"]["score"], reverse=True):
            edge_id = row["edge_id"]
            candidate_ids = set(map_ids[edge_id])
            members = row["match"]["members"]
            if candidate_ids & seen or any(k in used and used[k]!=edge_id for k in members):
                continue
            seen.update(candidate_ids)
            used.update((k,edge_id) for k in members)
            saved = state["export"](row,"aerial_supported_candidate")
            saved["aerial_reference_indices"] = sorted(candidate_ids)
            self.edges.append(saved)
        self.counts["aerial_candidates_retained"] = len(seen)
        state["save"]("aerial_roof_diagnostic.json", self.counts)
        state["save"]("aerial_roof_matches.json", self.edges)


def pose_from_original(photo, path, reference, model, View, fit_relative_sample):
    for fraction, seed in ((.5,13),(.35,7),(.4,42),(.25,13)):
        cv.setRNGSeed(seed)
        fit = fit_relative_sample(View(path.name,"Video",photo,fraction,0),
                                  {"frame_index":0,"time_from_clip_start_s":0.},
                                  reference,model)
        if fit:
            return np.asarray(fit["fit"]["rotation_world_to_camera"]), fit["fit"]["focal_length_px"]
    return None


def ordinary_quality(corners, edges, width):
    buildings = len({str(a["building_id"]) for a in corners + edges})
    return covered_thirds(corners,edges,width), buildings, len(corners), len(edges)


def fit_rows(corners, edges, aerial=()):
    replacements = {a["edge_id"]:a for a in aerial}
    remaining = [edge for edge in edges if edge["edge_id"] not in replacements]
    rows = observed_rows(corners, remaining)
    rows.extend((building,p,seen,normal,1.5)
                for building,p,seen,normal,_ in observed_rows([],list(aerial)))
    return rows


def summarize_options(directory, choices):
    if not choices:
        return
    dest = directory/"initial_hypotheses.csv"
    with dest.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(choices[0]))
        writer.writeheader()
        writer.writerows(choices)


def main(seed_estimator=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("photo_dir",type=Path)
    parser.add_argument("step16",type=Path)
    parser.add_argument("aerial_reference",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    sys.path.insert(0,str(args.project.resolve()))
    from video_calibration import View, fit_relative_sample, reference_camera

    cv.setNumThreads(2)
    reference, model = reference_camera()
    original = np.asarray(model["rotation_world_to_camera"]), model["focal_length_px"]
    center = -original[0].T @ np.asarray(model["translation_world_to_camera_m"])
    reference_heading = heading(original)
    source = read_json(args.aerial_reference)
    auxiliary = [(i,row) for i,row in enumerate(source) if row["sector"] in {"W","NW"}
                 and row["aerial_status"] == "corner_supported_candidate"]
    roofs = defaultdict(list)
    for i,row in auxiliary:
        roofs[str(row["building_id"])].append((i,np.array([row["start_enu_m"],row["end_enu_m"]])))
    (args.output/"west_northwest_candidates.json").write_text(json.dumps([
        dict(row,reference_index=i) for i,row in auxiliary
    ],indent=2))
    coarse_edges = np.array([[row["start_enu_m"],row["end_enu_m"]] for row in source
                             if not reserve(row["building_id"]) and row["length_m"] >= 8])
    matcher = step16_source(args.step16,audit_roofs=True)
    report = []

    for stamp in ("090753","090757","090806","090822","090828"):
        path = args.photo_dir/f"20261215_{stamp}.jpg"
        photo = cv.imread(str(path))
        if photo is None:
            raise OSError(f"Could not read {path}")
        h,w = photo.shape[:2]
        photo = cv.resize(photo,(1920,round(h*1920/w)),interpolation=cv.INTER_AREA)
        width = photo.shape[1]
        principal = np.array(photo.shape[1::-1])/2
        direct = pose_from_original(photo,path,reference,model,View,fit_relative_sample)
        directory = args.output/path.stem
        directory.mkdir()
        if direct is not None:
            poses, seed_source = [direct], "direct_original"
        elif seed_estimator is not None:
            poses, seed_source = seed_estimator(photo,coarse_edges,center,directory)
        else:
            poses, seed_source = coarse(photo,coarse_edges,center,count=3), "3d_coarse"
        print(f"\n{path.name} · {len(poses)} initial pose(s)",flush=True)
        row = dict(photo=path.name,status="insufficient_seed",
                   seed_source=seed_source,
                   working_width_px=width, hypotheses_tested=len(poses), selected_hypothesis=None,
                   mapped_aerial_roofs=None, visible_aerial_roofs=None, aerial_line_hypotheses=None,
                   retained_aerial_roofs=None, train_thirds=None, check_buildings=None, check_thirds=None,
                   initial_check_rms_px=None, map_check_rms_px=None, aerial_check_rms_px=None)
        for label in ("initial","map","aerial"):
            for measurement in ("heading","delta_from_original_deg","pitch_deg","hfov_deg"):
                row[label+"_"+measurement] = None
        report.append(row)

        def training(label, pose):
            def allowed(b):
                return not reserve(b)

            audit = RoofAudit(roofs,allowed)
            corners, edges, _ = run_match(matcher,args.project,directory/label,photo,pose,
                                          model,center,args.aerial_reference,allowed,audit=audit)
            return corners, edges, audit

        options, table = [], []
        for index, pose in enumerate(poses,1):
            name = f"seed_{index:02}"
            try:
                corners, edges, audit = training(name,pose)
            except RuntimeError as error:
                print(f"{name}: {error}",flush=True)
                continue
            quality = ordinary_quality(corners,edges,width)
            options.append((quality,index,pose,corners,edges,audit))
            table.append(dict(seed=name,heading=heading(pose),supported_thirds=quality[0],
                              supported_buildings=quality[1],ordinary_corners=quality[2],
                              ordinary_edges=quality[3],**audit.counts))
        summarize_options(directory,table)
        if not options:
            continue

        _, index, pose, corners, edges, audit = max(options,key=lambda option:option[0])
        row["selected_hypothesis"] = f"seed_{index:02}"
        row["mapped_aerial_roofs"] = audit.counts["projected_map_candidates"]
        row["visible_aerial_roofs"] = audit.counts["visible_aerial_candidates"]
        row["aerial_line_hypotheses"] = audit.counts["aerial_candidates_with_line_hypothesis"]
        row["retained_aerial_roofs"] = audit.counts["aerial_candidates_retained"]
        row["train_thirds"] = covered_thirds(corners,edges+audit.edges,width)
        summarize_pose(row,"initial",pose,reference_heading)

        def refine(label, source_edges):
            initial_rows = fit_rows(corners,edges,source_edges)
            first, valid = fit_pose(initial_rows,pose,center,principal)
            if not valid:
                return pose, False
            fresh_corners, fresh_edges, fresh_audit = training(label+"_rematch",first)
            usable_aerial = fresh_audit.edges if label == "aerial" else ()
            if label == "aerial" and not usable_aerial:
                return first, True
            fresh = fit_rows(fresh_corners,fresh_edges,usable_aerial)
            second, valid = fit_pose(fresh,first,center,principal)
            if valid:
                first_error = np.median(np.abs(residuals(initial_rows,first,center,principal)))
                second_error = np.median(np.abs(residuals(initial_rows,second,center,principal)))
                if second_error <= first_error:
                    return second, True
            return first, True

        try:
            before, map_valid = refine("map",())
            after, aerial_valid = refine("aerial",audit.edges) if audit.edges else (pose,False)
            check_audit = RoofAudit({},reserve)
            check_corners, check_edges, _ = run_match(
                matcher,args.project,directory/"heldout",photo,pose,model,center,
                args.aerial_reference,reserve,audit=check_audit)
        except RuntimeError as error:
            row["status"] = f"matching_unavailable: {error}"
            continue
        if map_valid:
            summarize_pose(row,"map",before,reference_heading)
        if aerial_valid:
            summarize_pose(row,"aerial",after,reference_heading)
        checks = observed_rows(check_corners,check_edges)
        row["check_buildings"] = len({a[0] for a in checks})
        row["check_thirds"] = covered_thirds(check_corners,check_edges,width)
        models = [("Initial",pose)]
        models += [("3D map",before)] if map_valid else []
        models += [("3D map + aerial",after)] if aerial_valid else []

        for label, candidate, valid in (("initial",pose,True),("map",before,map_valid),
                                         ("aerial",after,aerial_valid)):
            if checks and valid:
                error = residuals(checks,candidate,center,principal)
                row[label+"_check_rms_px"] = round(float(np.sqrt(np.mean(error**2))),3)

        row["status"] = "insufficient_heldout_support"
        if not audit.edges:
            row["status"] = "no_aerial_roof_correspondence"
        elif not (map_valid and aerial_valid):
            row["status"] = "insufficient_fit_support"
        elif row["train_thirds"] == 3 and row["check_buildings"] >= 2 and row["check_thirds"] >= 2:
            row["status"] = ("automatic_check_improved" if row["aerial_check_rms_px"]
                             < row["map_check_rms_px"] else "automatic_check_not_improved")
        draw_checks(directory/"comparison.jpg",photo,checks,models,center,principal)
        print(path.name,row["status"],flush=True)
    with (args.output/"comparison.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    print(f"Output: {args.output}",flush=True)


if __name__ == "__main__":
    main()
