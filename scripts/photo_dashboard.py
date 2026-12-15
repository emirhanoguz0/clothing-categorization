"""EXP-016: offline interactive photo review UI for EXP-013 saved model outputs.

No inference, network calls, GUI framework dependency or write to original datasets.
Run on Windows from repository root, where scripts/photo_dashboard.py will live:
  .\\.venv-rfdetr\\Scripts\\python.exe scripts\\photo_dashboard.py --batch-dir "C:\\...\\batch_rfdetr_..."

The script uses the newest dinov2_batch_*/result.json in that particular batch
unless --result-json explicitly selects a run. Writes a fresh, self-contained
HTML page; CSS/JS/results are embedded, image files remain relative local paths.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Collection
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.local_app.instance_focus import focus_states, model_rows, valid_bbox
from src.local_app.result_view import PARENT_TR

EXPECTED_CLASSES = (
    "shirt, blouse", "top, t-shirt, sweatshirt", "jacket", "pants",
    "shorts", "skirt", "coat", "dress",
)
SCHEMA = "exp013-dinov2-batch-v1"
EXPECTED_IDS = (128, 135, 136, 137, 141, 142, 143, 146, 147, 149,
                154, 225, 229, 230, 234, 317)


class DashboardContractError(ValueError):
    """The pre-recorded model results do not satisfy the expected UI contract."""


def _prob(v: object) -> bool:
    return type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1


def _pred_index(items: object, count: int, label: str) -> dict[int, dict]:
    if not isinstance(items, list) or len(items) != count:
        raise DashboardContractError(f"Expected {count} {label} predictions")
    result = {}
    for row in items:
        if (not isinstance(row, dict) or type(row.get("attribute_id")) is not int
                or not isinstance(row.get("attribute_name"), str)
                or not _prob(row.get("score"))):
            raise DashboardContractError(f"Invalid {label} attribute prediction")
        aid = row["attribute_id"]
        if aid in result:
            raise DashboardContractError(f"Duplicate {label} attribute ID {aid}")
        result[aid] = row
    return result


def _available_predictions(g: dict, model: str, count: int) -> dict:
    try:
        rows = model_rows(g, model)
    except ValueError as exc:
        raise DashboardContractError(str(exc)) from exc
    if rows == [] and g[model].get("status") in {"unavailable", "error", "failed"}:
        return {}
    return _pred_index(rows, count, model)


def validate_result(report: dict) -> dict:
    """Fail on misaligned model rows instead of displaying a misleading comparison."""
    if (not isinstance(report, dict) or report.get("schema") != SCHEMA
            or report.get("dinov2_attribute_count") != 30
            or report.get("efficientnet_attribute_count") != 19
            or report.get("common_attribute_count") != 16):
        raise DashboardContractError("Unsupported EXP-013 report/schema")
    images, instances = report.get("images"), report.get("instances")
    if not isinstance(images, list) or not isinstance(instances, list):
        raise DashboardContractError("Missing images or instances")
    if (report.get("original_sample_count") != len(images)
            or report.get("processed_garment_count") != len(instances)
            or report.get("skipped_missing_mask_count") != 0):
        raise DashboardContractError("Count mismatch or skipped detector masks")
    names = {}
    for idx, row in enumerate(images):
        if not isinstance(row, dict) or row.get("sample_id") != f"{idx:03d}":
            raise DashboardContractError("Images must use the original ordered 3-digit IDs")
        name = row.get("image_filename")
        if (not isinstance(name, str) or not name
                or Path(name).name != name or "\\" in name or "<" in name):
            raise DashboardContractError("Unexpected image file name")
        names[row["sample_id"]] = name
    seen = set()
    class_counts = Counter()
    dino_count = efficient_count = common_count = 0
    for g in instances:
        if not isinstance(g, dict):
            raise DashboardContractError("Garment must be an object")
        sid, idx = g.get("sample_id"), g.get("instance_index")
        if (sid not in names or g.get("image_name") != names[sid]
                or type(idx) is not int or not 0 <= idx <= 999):
            raise DashboardContractError("Garment and image references do not match")
        if (sid, idx) in seen:
            raise DashboardContractError("Duplicate garment identity")
        seen.add((sid, idx))
        seg = g.get("segmentation")
        if (not isinstance(seg, dict) or type(seg.get("class_id")) is not int
                or seg["class_id"] not in range(8)
                or seg.get("class_name") != EXPECTED_CLASSES[seg["class_id"]]
                or not _prob(seg.get("confidence"))):
            raise DashboardContractError("Invalid segmentation category or confidence")
        class_counts[seg["class_name"]] += 1
        bbox = seg.get("bbox_xyxy")
        if bbox is not None and not valid_bbox(bbox):
            raise DashboardContractError("Invalid saved bbox")
        if "mask_available" in seg and type(seg["mask_available"]) is not bool:
            raise DashboardContractError("Invalid saved mask availability")
        dino = _available_predictions(g, "dinov2", 30)
        efficient = _available_predictions(g, "efficientnet", 19)
        dino_count += len(dino)
        efficient_count += len(efficient)
        for row in efficient.values():
            if (not _prob(row.get("threshold"))
                    or type(row.get("above_threshold")) is not bool
                    or row["above_threshold"] != (row["score"] >= row["threshold"])):
                raise DashboardContractError("EfficientNet calibration decision mismatch")
        common = g.get("common16")
        if not dino or not efficient:
            if common != []:
                raise DashboardContractError("Shared scores unavailable when either model failed")
            continue
        if not isinstance(common, list) or len(common) != 16:
            raise DashboardContractError("Expected exactly 16 shared rows")
        ids = set()
        for row in common:
            if not isinstance(row, dict):
                raise DashboardContractError("Invalid common row")
            aid = row.get("attribute_id")
            if aid in ids or aid not in dino or aid not in efficient:
                raise DashboardContractError("Unmapped or duplicate common ID")
            ids.add(aid)
            a, b = dino[aid], efficient[aid]
            if (row.get("name") != a["attribute_name"]
                    or not math.isclose(row.get("dinov2_score", -1), a["score"], abs_tol=1e-7)
                    or not math.isclose(row.get("efficientnet_score", -1), b["score"], abs_tol=1e-7)
                    or not math.isclose(row.get("efficientnet_threshold", -1), b["threshold"], abs_tol=1e-7)
                    or row.get("efficientnet_above_threshold") is not b["above_threshold"]):
                raise DashboardContractError("Shared row disagrees with model-specific predictions")
        common_count += len(common)
        if ids != set(EXPECTED_IDS):
            raise DashboardContractError("Unexpected 16 Fashionpedia attribute IDs")
    return {"images": len(images), "garments": len(instances),
            "dino_scores": dino_count, "efficient_scores": efficient_count,
            "common_rows": common_count,
            "class_counts": dict(sorted(class_counts.items()))}


def _flatten(report: dict, focus_context: dict | None = None, *, subtype_results: bool = False,
             original_samples: Collection[str] = ()) -> dict:
    """Keep the UI JSON concise; never insert source image bytes into HTML."""
    states = focus_states(report, focus_context)
    if subtype_results:
        from src.local_app.photo_result_bridge import photo_result_states
        results = photo_result_states(report, focus_context)
    else:
        results = {}
    images = []
    for img in report["images"]:
        sid = img["sample_id"]
        garments = []
        for g in report["instances"]:
            if g["sample_id"] != sid:
                continue
            idx = g["instance_index"]
            a = g["common16"]
            garments.append({
                **states[(sid, idx)],
                **({'resultView': results[(sid, idx)]} if subtype_results else {}),
                "index": idx, "name": g["segmentation"]["class_name"],
                "displayName": PARENT_TR[g["segmentation"]["class_name"]],
                "confidence": g["segmentation"]["confidence"],
                "bbox": g["segmentation"].get("bbox_xyxy"),
                "crop": (f"../samples/{sid}/instances/instance_{idx:03d}_masked.png"
                         if g["segmentation"].get("mask_available", True) else None),
                "bboxCrop": f"../samples/{sid}/instances/instance_{idx:03d}_bbox.png",
                "dino": [[int(p["attribute_id"]), p["attribute_name"], float(p["score"])]
                         for p in model_rows(g, "dinov2")],
                "enet": [[int(p["attribute_id"]), p["attribute_name"], float(p["score"]),
                          float(p["threshold"]), p["above_threshold"]]
                         for p in model_rows(g, "efficientnet")],
                "shared": [[int(p["attribute_id"]), p["name"], float(p["dinov2_score"]),
                            float(p["efficientnet_score"]), float(p["efficientnet_threshold"]),
                            p["efficientnet_above_threshold"]]
                           for p in a],
                "maxGap": max((abs(p["dinov2_score"] - p["efficientnet_score"])
                               for p in a), default=0),
                "flagged": sum(abs(p["dinov2_score"] - p["efficientnet_score"]) >= .5
                               for p in a),
            })
        images.append({"id": sid, "name": img["image_filename"],
                       "overlay": f"../samples/{sid}/overlay.png",
                       "original": f"../samples/{sid}/original.jpg" if sid in original_samples else None,
                       "garments": sorted(garments, key=lambda g: g["index"])})
    return {"images": images, "summary": {
        "imageCount": report["original_sample_count"],
        "garmentCount": report["processed_garment_count"],
        "checkpointHash": report["dinov2_checkpoint_sha256"],
        "source": report["source"]}}


def render_dashboard(report: dict, *, focus_context: dict | None = None, subtype_results: bool = False,
                     original_samples: Collection[str] = ()) -> str:
    validate_result(report)
    payload = _flatten(report, focus_context, subtype_results=subtype_results, original_samples=original_samples)
    compact = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # Escaping embedded data prevents a filename or attribute name from closing <script>.
    compact = (compact.replace("<", "\\u003c").replace(">", "\\u003e")
               .replace("&", "\\u0026").replace("\u2028", "\\u2028")
               .replace("\u2029", "\\u2029"))
    template = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Clothing Categorization · Analysis Result</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'">
<style>
:root{color-scheme:dark;background:#101512;color:#eef4ef;font:16px/1.55 system-ui,Segoe UI,sans-serif;
  --surface:#19231e;--inset:#111a15;--edge:#37483e;--muted:#b5c4bb;--accent:#b8efd0;--gold:#ffe1a4}
*{box-sizing:border-box}[hidden]{display:none!important}
body{max-width:1192px;margin:auto;padding:28px 24px 40px;overflow-wrap:anywhere}
h1,h2,h3,p,figure{margin:0}h1{font-size:clamp(2.25rem,5vw,4rem);line-height:1.06;letter-spacing:-.055em}
h2{font-size:1.25rem;letter-spacing:-.02em}h3{font-size:1rem}
p,.muted,small{color:var(--muted)}a,summary{color:var(--accent)}
.masthead,.panehd,.tabhead,.viewSwitch{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.masthead{border-bottom:1px solid var(--edge);padding-bottom:18px}.brand{font-weight:750;letter-spacing:-.025em}
.local,.sectionHint{font-size:.875rem}.local{color:var(--accent)}
.intro{margin:clamp(24px,5vw,55px) 0 24px}.intro p,.sectionHint{margin-top:7px}
.stage,.modelGrid{display:grid;gap:18px;align-items:start}
.stage{grid-template-columns:minmax(0,3fr) minmax(0,2fr)}
.modelGrid{grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.pane,.shared,.photo-nav{min-width:0;background:var(--surface);border:1px solid var(--edge);border-radius:18px;padding:18px}
.hero{width:100%;height:clamp(260px,34vw,440px);object-fit:contain;display:block;background:var(--inset);border-radius:12px;margin-top:14px}
.panehd span,.focusStatus,.count{font-size:.875rem;color:var(--muted)}.count{font-weight:650}
.viewSwitch{justify-content:start;margin-top:12px}.viewSwitch button[aria-pressed="true"]{color:var(--accent);border-color:#8ab9a1}
button,input,textarea,select{font:inherit;color:inherit;min-width:0}
button,summary,select{cursor:pointer}
button{max-width:100%;min-height:44px;background:#20372b;color:#f0faf3;border:1px solid #587866;border-radius:9px;padding:8px 12px;font-weight:650}
button:hover:not(:disabled){background:#304d3d}button:disabled{opacity:.55;cursor:not-allowed}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
input,select,textarea{width:100%;max-width:100%;background:var(--inset);border:1px solid #587866;border-radius:8px;padding:8px 10px;min-height:44px}
textarea{min-height:84px;resize:vertical}
summary{width:fit-content;max-width:100%;padding:8px 0;min-height:44px;align-content:center;overflow-wrap:anywhere}
.photo-nav{margin-bottom:16px}.photo-nav>summary{font-weight:650}
.filters,.fields,.focusTools .filters{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.filters label,.fields label{display:grid;gap:3px;font-size:.875rem;color:var(--muted)}
#photoList{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(178px,100%),1fr));gap:7px;margin-top:10px;max-height:220px;overflow-y:auto}
.photo{text-align:left;background:var(--inset);border-color:var(--edge)}
.photo.active,.gar.active{border-color:#8ab9a1;background:#223c2f}
.photo small{display:block;font-weight:400}
.garlist{display:grid;gap:7px;margin-top:10px;max-height:250px;overflow-y:auto}
.gar{display:grid;grid-template-columns:48px minmax(0,1fr);gap:10px;align-items:center;text-align:left;width:100%;padding:7px 9px;background:var(--inset);border-color:var(--edge)}
.gar img,.gar .no-crop{width:48px;height:48px;object-fit:contain;background:#0d1510;border-radius:7px}
.gar b,.gar small{display:block}.gar small{font-weight:400}
.focusTools{margin-top:6px}.focusStatus{display:block;margin-top:3px}
#focusPanel{border-top:1px solid var(--edge);margin-top:14px;padding-top:12px}
.focusBody{display:flex;align-items:center;gap:12px}.focusBody>div{flex:1;min-width:0}
#selectedCrop{width:72px;max-width:30%;height:78px;object-fit:contain;background:var(--inset);border-radius:8px}
#selectedScore{font-size:.875rem}
#selectedGarmentInfo p{margin-top:5px;font-size:.875rem}
#selectedGarmentInfo section{margin-top:10px;padding:10px 12px;border:1px solid var(--edge);border-radius:10px;background:var(--inset)}
.tag,.flagged{color:var(--gold)}
.subtype-status{font-size:.875rem;color:var(--accent)}
.detail,.shared{margin-top:15px}
.model{padding:12px 14px;background:var(--inset);border:1px solid var(--edge);border-radius:11px;min-width:0}
.model p,.model h3+div{margin-top:7px}.model .muted{font-size:.875rem}
.attr{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:10px;padding:7px 0;border-bottom:1px solid var(--edge)}
.attr:last-child{border-bottom:0}.attrvalue,.num{font-variant-numeric:tabular-nums;text-align:right}
#attributeFilter{width:min(100%,240px)}
.shared table{border-collapse:collapse;width:100%;table-layout:fixed;margin-top:10px;font-size:.875rem}
.shared th,.shared td{border-bottom:1px solid var(--edge);padding:9px;text-align:left;vertical-align:top}
#sharedComparison th:first-child{width:36%}#sharedComparison th:not(:first-child),.shared td.num{text-align:right}
.tablewrap{overflow-x:auto}.tablewrap table{min-width:560px}
.cell-label{display:none}.shared td[colspan]{text-align:left;color:var(--muted)}
.review .fields{margin:10px 0;grid-template-columns:minmax(0,1fr) minmax(0,2fr)}
.technical{font-size:.875rem;color:var(--muted)}
.technical dl{margin:0;display:grid;grid-template-columns:minmax(0,auto) minmax(0,1fr);gap:4px 10px}
.technical dd{margin:0}.footer{margin-top:20px;font-size:.875rem;color:var(--muted)}
.empty{padding:14px 0;color:var(--muted)}
@media(max-width:760px){body{padding:16px 14px 30px}.stage,.modelGrid,.filters,.review .fields,.focusTools .filters{grid-template-columns:minmax(0,1fr)}
  .stage{gap:12px}.pane,.shared,.photo-nav{padding:14px}.hero{height:clamp(200px,66vw,320px)}
  #sharedComparison table,#sharedComparison tbody{display:block}
  #sharedComparison thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
  #sharedComparison tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px 10px;background:var(--inset);
    border:1px solid var(--edge);border-radius:10px;margin-top:8px;padding:10px}
  #sharedComparison td{border:0;text-align:left;padding:0}
  #sharedComparison td:first-child,#sharedComparison td[colspan]{grid-column:1/-1}
  .cell-label{display:block;font-size:.75rem;color:var(--muted)}
}
</style></head><body>
<header class="masthead"><strong class="brand">Clothing Categorization</strong><span class="local">Local result</span></header>
<main>
 <div class="intro"><h1>Analysis result</h1><p>Inspect the photo and select the garment whose details you want to see.</p></div>
 <details class="photo-nav" id="photoNavigator" hidden>
  <summary>Photos · <span id="nImages"></span> photos, <span id="nGarments"></span> garments</summary>
  <div class="filters"><label for="photoSearch">Search photo or category<input id="photoSearch" autocomplete="off"></label>
  <label for="photoFilter">Review filter<select id="photoFilter"><option value="all">All photos</option><option value="flag">Containing a raw score gap ≥ 0.50</option><option value="priority">Suggested review cases</option></select></label></div>
  <p class="sectionHint" id="photoCount"></p><div id="photoList"></div>
 </details>
 <div class="stage">
  <figure class="pane">
   <figcaption class="panehd"><div><h2 id="selectedPhotoLabel">Photo</h2><span id="selectedPhotoMeta"></span></div><span class="count" id="garmentTotal"></span></figcaption>
   <div id="photoViews" class="viewSwitch" role="group" aria-label="Photo view" hidden>
    <button id="showOriginal" type="button" aria-pressed="false">Original photo</button><button id="showMasks" type="button" aria-pressed="true">RF-DETR masks</button>
   </div>
   <img class="hero" id="photoOverlay" alt="RF-DETR segmentation masks on the photo" hidden>
   <p class="empty" id="photoEmpty" hidden>There is no photo to show.</p>
  </figure>
  <section class="pane" aria-labelledby="garmentTitle">
   <h2 id="garmentTitle">Detected garments</h2>
   <div class="garlist" id="garmentList" role="group" aria-label="Garment selection; arrow keys, Home and End"></div>
   <details class="focusTools" id="garmentTools" hidden>
    <summary>Filter garment selection</summary>
    <div class="filters"><label for="garmentFilter">Category or number<input id="garmentFilter" type="search" autocomplete="off"></label>
    <label for="garmentSelect">Garment to focus<select id="garmentSelect"></select></label></div>
   </details>
   <section id="focusPanel" aria-label="Selected garment details" hidden>
    <div class="focusBody"><img id="selectedCrop" alt="Masked crop of the selected garment" hidden>
     <div><h3 id="selectedGarmentId"></h3><p id="selectedScore"></p><span id="focusStatus" class="focusStatus" role="status" aria-live="polite"></span></div>
    </div><div id="selectedGarmentInfo"></div>
   </section>
  </section>
 </div>
 <div id="attributeResults" hidden>
  <section class="pane detail" aria-labelledby="propertiesTitle">
   <div class="tabhead"><h2 id="propertiesTitle">Attributes of the selected garment</h2><button id="toggleDetails" type="button" aria-expanded="false">Show all scores</button></div>
   <p class="sectionHint">DINOv2 scores are uncalibrated raw sigmoid values and 0.50 is not a decision threshold. EfficientNet thresholds were calibrated with weak labels. These scores are not accuracy percentages.</p>
   <div id="modelPanels" class="modelGrid detail"></div>
  </section>
  <details class="shared" id="sharedComparison">
   <summary><strong>16 shared attributes</strong></summary>
   <div class="tabhead"><p class="sectionHint">Raw scores are matched by the same Fashionpedia ID. Score gaps are for review and do not measure model superiority.</p>
   <input aria-label="Filter shared attributes" id="attributeFilter" placeholder="Attribute name or ID"></div>
   <table role="table" aria-label="Shared model scores"><thead><tr role="row"><th scope="col" role="columnheader">Attribute / ID</th><th scope="col" role="columnheader">DINOv2 raw</th><th scope="col" role="columnheader">EfficientNet raw</th><th scope="col" role="columnheader">EfficientNet threshold</th><th scope="col" role="columnheader">Absolute gap</th></tr></thead><tbody id="sharedRows"></tbody></table>
  </details>
 </div>
 <details class="shared review" id="humanReview">
  <summary><strong>Human review</strong></summary><p class="sectionHint">Notes are kept while this tab is open. Download the JSON file to save them. Enter the verdict only after inspecting the photo and the reference label, if there is one.</p>
  <div class="fields"><label for="verdict">Review result<select id="verdict"><option value="unreviewed">Not reviewed</option><option value="correct">Agrees with the reference</option><option value="incorrect">Disagrees with the reference</option><option value="uncertain">Undecided / not visible</option></select></label>
  <label for="reviewNotes">Explanation / reference basis<textarea id="reviewNotes"></textarea></label></div>
  <button id="exportReviews" type="button">Download review notes as JSON</button>
 </details>
 <div class="footer">Results are model predictions.</div>
</main>


<script type="application/json" id="appData">__DATA__</script>
<script>
(()=>{'use strict';
const data=JSON.parse(document.getElementById('appData').textContent);
const $=id=>document.getElementById(id), reviews={},priority=new Set(['000','002','003','005','009','015','017','018']);
let photo=0,garmentKey=null,details=false,originalView=false;
const emptyPhoto={id:'',name:'',overlay:null,original:null,garments:[]};
const current=()=>data.images[photo]||emptyPhoto;
const fmt=(v,n=3)=>Number(v).toFixed(n);
const detectScore=g=>'Detection score '+fmt(g.confidence*100,1)+'%';
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function active(){return current().garments.find(g=>g.viewKey===garmentKey)}
function key(){return active()?.viewKey||null}
function saveReview(){const g=active();if(!g)return;reviews[g.viewKey]={sample_id:current().id,instance_index:g.index,verdict:$('verdict').value,notes:$('reviewNotes').value}}
function idLabel(g){return 'Garment #'+g.index+' · '+(g.garmentId?'Identity verified':'Identity not verified')}
function contains(name,q){
 return name.toLowerCase().includes(q.toLowerCase())||name.toLocaleLowerCase('tr').includes(q.toLocaleLowerCase('tr'));
}
function matchName(g,q){return contains(g.name,q)||contains(g.displayName,q)}
function visibleGarments(){
 const q=$('garmentFilter').value.trim();
 return current().garments.filter(g=>matchName(g,q)||String(g.index)===q);
}
function ensureSelection(){const arr=visibleGarments();if(!arr.some(g=>g.viewKey===garmentKey))garmentKey=arr[0]?.viewKey||null}
function selectPhoto(i){saveReview();photo=i;originalView=false;$('garmentFilter').value='';garmentKey=null;ensureSelection();renderAll()}
function selectGarment(k,focusButton=false){
 if(!visibleGarments().some(g=>g.viewKey===k))return;
 saveReview();garmentKey=k;renderSelection();
 if(focusButton)[...$('garmentList').querySelectorAll('[data-g]')].find(b=>b.dataset.g===k)?.focus();
}
function filteredPhotos(){
 const search=$('photoSearch').value.trim(),filter=$('photoFilter').value;
 return data.images.map((p,i)=>({p,i})).filter(({p})=>
  (p.id.includes(search)||contains(p.name,search)||p.garments.some(g=>matchName(g,search)))&&
  (filter==='all'||filter==='priority'&&priority.has(p.id)||filter==='flag'&&p.garments.some(g=>g.flagged)));
}
function renderSidebar(){
 const matches=filteredPhotos(), list=$('photoList');
 $('photoCount').textContent=matches.length+' / '+data.images.length+' photos';
 list.innerHTML=matches.map(({p,i})=>'<button type="button" class="photo '+(photo===i?'active':'')+'" data-index="'+i+'" aria-pressed="'+(photo===i)+'">'+
  esc(p.name)+'<small>Photo '+esc(p.id)+' · '+p.garments.length+' garments</small></button>').join('')||
  '<p class="empty">No photo found.</p>';
 list.querySelectorAll('button[data-index]').forEach(b=>b.addEventListener('click',()=>selectPhoto(Number(b.dataset.index))));
}
function renderPhotoView(){
 const p=current(), picture=$('photoOverlay'), showOriginal=originalView&&p.original;
 const src=showOriginal?p.original:p.overlay;
 $('photoViews').hidden=!p.original;
 $('showOriginal').setAttribute('aria-pressed',Boolean(showOriginal));
 $('showMasks').setAttribute('aria-pressed',!showOriginal);
 picture.hidden=!src;
 picture.alt=showOriginal?'Analyzed photo':'RF-DETR segmentation masks on the photo';
 if(src)picture.src=src;else picture.removeAttribute('src');
 $('photoEmpty').hidden=Boolean(src);
}
function renderPhoto(){
 const p=current();
 $('selectedPhotoLabel').textContent=p.overlay?(p.original?'Photo':'Photo · RF-DETR masks'):'Photo';
 $('selectedPhotoMeta').textContent=p.name;
 $('garmentTotal').textContent=p.garments.length+' garments detected';
 $('garmentTools').hidden=p.garments.length<2;
 renderPhotoView();
}
function renderGarments(){
 const arr=visibleGarments(), list=$('garmentList');
 $('garmentSelect').innerHTML=arr.map(g=>'<option value="'+esc(g.viewKey)+'">#'+g.index+' · '+esc(g.displayName)+'</option>').join('')||
  '<option value="">No garment</option>';
 $('garmentSelect').disabled=!arr.length;
 list.innerHTML=arr.map(g=>'<button type="button" class="gar" data-g="'+esc(g.viewKey)+'" aria-controls="focusPanel">'+
  (g.crop?'<img src="'+g.crop+'" alt="" loading="lazy">':'<span class="no-crop" aria-hidden="true"></span>')+
  '<span><b>#'+g.index+' · '+esc(g.displayName)+'</b><small>'+detectScore(g)+(g.crop?'':' · No mask')+'</small></span></button>').join('')||
  '<p class="empty">'+(current().garments.length?'No garment matches the filter.':'No garment detected.')+'</p>';
 list.querySelectorAll('[data-g]').forEach(b=>b.addEventListener('click',()=>selectGarment(b.dataset.g,true)));
}
function renderFocus(){
 const g=active();
 $('garmentSelect').value=g?.viewKey||'';
 for(const b of $('garmentList').querySelectorAll('[data-g]')){
  const chosen=b.dataset.g===garmentKey;
  b.classList.toggle('active',chosen);b.setAttribute('aria-pressed',chosen);
 }
 $('focusPanel').hidden=!g;
 $('selectedGarmentId').textContent=g?'#'+g.index+' · '+g.displayName:'';
 $('selectedScore').textContent=g?detectScore(g)+(g.crop?'':' · No masked crop'):'';
 $('focusStatus').textContent=g?idLabel(g):'';
 $('selectedCrop').hidden=!g?.crop;
 if(g?.crop)$('selectedCrop').src=g.crop;else $('selectedCrop').removeAttribute('src');
 $('selectedGarmentInfo').innerHTML=g?'<details class="technical"><summary>Technical identity</summary><dl>'+
  '<dt>Source category</dt><dd>'+esc(g.name)+'</dd><dt>Identity status</dt><dd>'+esc(g.identityStatus)+'</dd>'+
  (g.garmentId?'<dt>Garment ID</dt><dd>'+esc(g.garmentId)+'</dd>':'')+
  '<dt>Bounding box</dt><dd>'+esc(g.bbox?g.bbox.join(', '):'Unknown')+'</dd>'+
  (g.resultView?'':'<dt>Subtype status</dt><dd>'+esc(g.subtype.status)+(g.subtype.label_id?' · '+esc(g.subtype.label_id):'')+'</dd>')+
  '</dl>'+g.warnings.map(w=>'<p class="tag">'+esc(w)+'</p>').join('')+'</details>':'';

 if(g?.resultView){
  const v=g.resultView, panel=document.createElement('section');
  panel.setAttribute('aria-label','Parent and subtype result');
  const subtypeConfidence=v.subtype_confidence===null?'Not shown':fmt(v.subtype_confidence*100,1)+'%';
  const dt=(k,x)=>x===undefined||x===null?'':'<dt>'+esc(k)+'</dt><dd>'+esc(x)+'</dd>';
  panel.innerHTML='<div class="panehd"><h3>'+esc(v.title)+'</h3><strong class="subtype-status">'+esc(v.state_label)+'</strong></div>'
   +(v.title===v.parent?'':'<p>Main category: '+esc(v.parent)+'</p>')
   +'<p>'+esc(v.summary??v.explanation)+'</p><p>Subtype confidence: '+subtypeConfidence+'</p>'
   +(v.experimental?'<details class="technical"><summary>Experimental limits</summary><p class="tag experimental" role="note"><b>'+esc(v.experimental)+'</b> · No OOD (out-of-distribution) check; because some class thresholds are 0.0, a wrong label is possible.</p><p>'+esc(v.experimental_notice)+'</p></details>':'')
   +'<details class="technical"><summary>Technical details</summary>'+(v.group_conflict?'<p>'+esc(v.explanation)+'</p>':'')
   +'<p>Raw attribute scores do not indicate subtype confidence.</p>'
   +'<dl><dt>Decision code</dt><dd>'+esc(v.reason)+'</dd>'+dt('Source subtype status',v.reported_state)+dt('Subtype model',v.subtype_model)
   +dt('Calibration',v.calibration_status)+dt('Identity status',v.identityStatus)+dt('Garment ID',v.garment_id)+'</dl></details>';
  $('selectedGarmentInfo').append(panel);
 }
 const saved=reviews[key()]||{verdict:'unreviewed',notes:''};$('verdict').value=saved.verdict;$('reviewNotes').value=saved.notes;$('verdict').disabled=!g;$('reviewNotes').disabled=!g;
}
function rows(source,type,all){
 if(!source.length)return '<p class="muted">No model output is available for this garment.</p>';
 const sorted=[...source].sort((a,b)=>b[2]-a[2]);
 const shown=all?sorted:(type==='dino'?sorted:sorted.filter(r=>r[4])).slice(0,4);
 return shown.map(r=>'<div class="attr"><div>'+esc(r[1])+' <small>#'+r[0]+'</small>'+
  (all&&type==='enet'?'<br><small>Threshold '+fmt(r[3])+(r[4]?' · At or above threshold':' · Below threshold')+'</small>':'')+
  '</div><div class="attrvalue">'+fmt(r[2])+'</div></div>').join('')||
  '<p class="muted">No attribute meeting the threshold was found. Below-threshold scores are not definite negatives.</p>';
}
function renderModel(){
 const g=active();
 $('modelPanels').innerHTML=g?'<section class="model"><h3>EfficientNet-B0 · 19 attributes</h3><p class="muted">Raw score · bounding-box crop</p>'+rows(g.enet,'enet',details)+
  '</section><section class="model"><h3>DINOv2 · 30 attributes</h3><p class="muted">Raw score · masked crop</p>'+rows(g.dino,'dino',details)+'</section>':'';
 $('toggleDetails').textContent=details?'Show the top scores':'Show all 19 and 30 scores';
 $('toggleDetails').setAttribute('aria-expanded',details);
}
function scoreCell(label,value,flagged=false){
 return '<td role="cell" class="num'+(flagged?' flagged':'')+'"><span class="cell-label" aria-hidden="true">'+label+'</span>'+value+'</td>';
}
function renderShared(){
 const g=active(), query=$('attributeFilter').value.trim();
 const shared=g?.shared.filter(r=>contains(r[1],query)||String(r[0]).includes(query))
  .sort((a,b)=>Math.abs(b[2]-b[3])-Math.abs(a[2]-a[3]))||[];
 $('sharedRows').innerHTML=shared.map(r=>{
  const gap=Math.abs(r[2]-r[3]);
  return '<tr role="row"><td role="cell">'+esc(r[1])+' <small>#'+r[0]+'</small></td>'+
   scoreCell('DINOv2 raw',fmt(r[2]))+scoreCell('EfficientNet raw',fmt(r[3]))+
   scoreCell('EfficientNet threshold',fmt(r[4])+(r[5]?' <span title="Threshold met">↑</span>':''))+
   scoreCell('Absolute gap',fmt(gap),gap>=.5)+'</tr>';
 }).join('')||'<tr role="row"><td role="cell" colspan="5">'+
  (g?.shared.length?'No attribute matches the filter.':'Shared scores are unavailable.')+'</td></tr>';
}
function renderSelection(){
 renderFocus();$('attributeResults').hidden=!active();renderModel();renderShared();
}
function renderAll(){renderSidebar();renderPhoto();renderGarments();renderSelection()}
$('showOriginal').addEventListener('click',()=>{originalView=true;renderPhotoView()});
$('showMasks').addEventListener('click',()=>{originalView=false;renderPhotoView()});
$('photoOverlay').addEventListener('error',()=>{
 if(originalView){originalView=false;renderPhotoView();$('photoViews').hidden=true}
 else{$('photoOverlay').hidden=true;$('photoEmpty').hidden=false}
});
$('garmentSelect').addEventListener('change',e=>selectGarment(e.target.value));
$('garmentFilter').addEventListener('input',()=>{saveReview();ensureSelection();renderGarments();renderSelection()});

$('garmentList').addEventListener('keydown',e=>{if(!['ArrowDown','ArrowUp','ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;const arr=visibleGarments();if(!arr.length)return;e.preventDefault();const i=arr.findIndex(g=>g.viewKey===garmentKey),n=e.key==='Home'?0:e.key==='End'?arr.length-1:(i+(['ArrowUp','ArrowLeft'].includes(e.key)?-1:1)+arr.length)%arr.length;selectGarment(arr[n].viewKey,true)});
$('photoSearch').addEventListener('input',renderSidebar);$('photoFilter').addEventListener('change',renderSidebar);$('attributeFilter').addEventListener('input',renderShared);$('toggleDetails').addEventListener('click',()=>{details=!details;renderModel()});$('verdict').addEventListener('change',saveReview);$('reviewNotes').addEventListener('input',saveReview);
$('exportReviews').addEventListener('click',()=>{saveReview();const records=Object.values(reviews).filter(r=>r.verdict!=='unreviewed'||r.notes.trim());const blob=new Blob([JSON.stringify({schema:'local-app-manual-review-v1',created_utc:new Date().toISOString(),records},null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const link=document.createElement('a');link.href=url;link.download='garment_review_'+new Date().toISOString().replace(/[:.]/g,'-')+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)});
$('nImages').textContent=data.summary.imageCount;$('nGarments').textContent=data.summary.garmentCount;
$('photoNavigator').hidden=data.images.length<2;ensureSelection();renderAll();
})();
</script></body></html>'''
    return template.replace("__DATA__", compact)


def choose_result(batch_dir: Path, explicit: Path | None) -> Path:
    batch = batch_dir.resolve()
    if not (batch / "samples").is_dir():
        raise FileNotFoundError(f"Missing saved samples/ directory in {batch}")
    if explicit is not None:
        path = explicit.resolve()
        if path.name != "result.json" or path.parent.parent != batch or not path.parent.name.startswith("dinov2_batch_"):
            raise DashboardContractError("--result-json must reference dinov2_batch_*/result.json in batch")
    else:
        candidates = sorted(batch.glob("dinov2_batch_*/result.json"))
        if not candidates:
            raise FileNotFoundError("No EXP-013 dinov2_batch_*/result.json found")
        path = candidates[-1].resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def create_dashboard(batch_dir: Path, report_path: Path, *, subtype_results: bool = False) -> tuple[Path, dict]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    summary = validate_result(data)
    batch = batch_dir.resolve()
    originals = set()
    for img in data["images"]:
        sample = batch / "samples" / img["sample_id"]
        if not (sample / "overlay.png").is_file():
            raise FileNotFoundError(f"Missing original overlay for {img['sample_id']}")
        original = (sample / "original.jpg").resolve()
        if original.is_relative_to(sample) and original.is_file():
            originals.add(img["sample_id"])
    for g in data["instances"]:
        if g["segmentation"].get("mask_available") is False:
            continue
        relative = f"instances/instance_{g['instance_index']:03d}_masked.png"
        crop = batch / "samples" / g["sample_id"] / relative
        if not crop.is_file():
            raise FileNotFoundError(f"Missing original stored mask crop: {crop}")
    folder = batch / ("photo_dashboard_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=False, exist_ok=False)
    dest = folder / "index.html"
    with dest.open("x", encoding="utf-8") as file:
        file.write(render_dashboard(data, subtype_results=subtype_results, original_samples=originals))
    return dest, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True,
                        help="Existing RF-DETR batch with samples/ and dinov2_batch_*/result.json")
    parser.add_argument("--result-json", type=Path,
                        help="Optional explicit EXP-013 result.json (default latest in that batch)")
    parser.add_argument("--subtype-results", action="store_true",
                        help="Show Turkish parent/subtype fallback panel; does not run a subtype model")
    args = parser.parse_args()
    source = choose_result(args.batch_dir, args.result_json)
    target, counts = create_dashboard(args.batch_dir, source, subtype_results=args.subtype_results)
    print("=== Offline photo dashboard PASS ===")
    print("Source:", source)
    print("Images:", counts["images"], "Garments:", counts["garments"])
    print("DINOv2 raw rows:", counts["dino_scores"],
          "EfficientNet rows:", counts["efficient_scores"],
          "common Fashionpedia IDs:", counts["common_rows"])
    print("HTML:", target)
    print("NOTE: Offline read-only browser UI, no new-photo inference or accuracy measurement.")


if __name__ == "__main__":
    main()
