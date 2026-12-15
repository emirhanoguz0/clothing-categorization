"""TBT2 T4 (EXPERIMENTAL, opt-in, default OFF): RF8 decoder query embedding -> linear 18-code subtype head.

The head reads the decoder query embedding of each RF-DETR detection (the ``class_embed`` input) and
returns one of the 18 class-structure-v1 subtype codes. It is metadata only: detector class, score, box,
mask and every export stay byte-identical (TBT2 Faz 2d G1). No training or threshold tuning happens here.

The head file (``.npz``: mu, sd, W, b, codes, rf8_checkpoint_sha256) is produced by
``scripts/tbt2_t4_tiles.py export-head``. It is only valid for the RF8 checkpoint it was trained on;
any other checkpoint makes the stage ``unavailable`` instead of guessing.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

STAGE_VERSION = "tbt2-t4-head-v1"
STATUS = "EXPERIMENTAL_OPT_IN_TBT2_T4"
NOTICE = (
    "Experimental subtype (TBT2 T4, optional): a linear 18-code head on the RF8 decoder embedding. "
    "The probability is the relative head score among the 18 codes for a detected garment; it is not calibrated and does not "
    "verify that the garment exists or that it is in-distribution. The head was trained with Fashionpedia v2b proxy labels; "
    "it is awaiting human acceptance (T1/T2a). The parent class, confidence and mask do not change."
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_head(path: Path) -> dict:
    """{mu, sd, W, b, codes, rf8_checkpoint_sha256, head_sha256}; ValueError if the shapes are inconsistent."""
    with np.load(path, allow_pickle=False) as z:
        head = {k: np.asarray(z[k], np.float64) for k in ("mu", "sd", "W", "b")}
        head["codes"] = [str(c) for c in z["codes"]]
        head["rf8_checkpoint_sha256"] = str(z["rf8_checkpoint_sha256"])
    d = head["mu"].shape[0]
    if (head["sd"].shape != (d,) or head["W"].shape != (len(head["codes"]), d)
            or head["b"].shape != (len(head["codes"]),) or not np.all(head["sd"] > 0)):
        raise ValueError("T4 head file has inconsistent shapes")
    head["head_sha256"] = sha256_file(path)
    return head


def head_probs(head: dict, X: np.ndarray) -> np.ndarray:
    """Linear head softmax (torch is not required)."""
    z = ((np.asarray(X, np.float64) - head["mu"]) / head["sd"]) @ head["W"].T + head["b"]
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def annotate(rows: list[dict], head: dict, top: int = 3) -> list[dict]:
    """{code, p, top3, origin} for each row (with an ``emb`` field); order and count are preserved."""
    if not rows:
        return []
    p = head_probs(head, np.stack([np.asarray(r["emb"], np.float64) for r in rows]))
    out = []
    for i, r in enumerate(rows):
        order = np.argsort(-p[i], kind="stable")[:top]
        out.append({"code": head["codes"][int(order[0])], "p": round(float(p[i, order[0]]), 4),
                    "top3": [[head["codes"][int(k)], round(float(p[i, k]), 4)] for k in order],
                    "origin": r.get("origin")})
    return out


def report_block(head: dict | None, *, status: str, rf8_checkpoint_sha256: str, reason: str | None = None) -> dict:
    """Path-free summary block for predictions.json."""
    return {"stage": STAGE_VERSION, "status": status, "reason": reason, "experimental": True,
            "head_sha256": head["head_sha256"] if head else None,
            "head_rf8_checkpoint_sha256": head["rf8_checkpoint_sha256"] if head else None,
            "rf8_checkpoint_sha256": rf8_checkpoint_sha256, "codes": head["codes"] if head else None,
            "effect": "metadata only; class, score, mask and exports unchanged", "notice": NOTICE}


def _selected_embeddings_numpy(last, qidx, keep) -> np.ndarray:
    """Convert selected decoder queries to NumPy, including CUDA tensors.

    Tensor.to('cpu') is required before NumPy conversion when RF-DETR runs on GPU;
    the CPU-only evaluation path masked this difference.
    """
    return last[qidx[keep]].detach().float().cpu().numpy()


class EmbeddingCapture:
    """Passively captures the ``class_embed`` input and the ``_select_topk`` query indices during the RF-DETR pass."""

    def __init__(self, model):
        self.model, self.cap = model, {}
        self.net, self.post = model.model.model, model.model.postprocess
        self.orig = self.post._select_topk
        self.handle = None
        self.enable()

    def enable(self):
        self.handle = self.net.class_embed.register_forward_hook(
            lambda _m, inp, _o: self.cap.__setitem__("hs", inp[0].detach()))

        def select(out_logits):
            res = self.orig(out_logits)
            self.cap["topk"] = tuple(t.detach() for t in res)
            return res

        self.post._select_topk = select

    def disable(self):
        self.handle.remove()
        self.post._select_topk = self.orig

    def rows(self, rgb: np.ndarray, full_shape, threshold: float) -> list[dict]:
        """``photo_segment._rfdetr_rows`` rows + ``emb`` and ``origin`` (full/tile)."""
        from scripts import photo_segment as ps
        self.cap.clear()
        rows = ps._rfdetr_rows(self.model, rgb, threshold)
        scores, _labels, qidx = (t[0] for t in self.cap["topk"])
        keep = scores > threshold
        hs = self.cap["hs"]
        last = (hs[-1] if hs.dim() == 4 else hs)[0]
        emb = _selected_embeddings_numpy(last, qidx, keep)
        if len(rows) != len(emb):
            raise ValueError(f"detection/embedding count mismatch: {len(rows)} != {len(emb)}")
        origin = "full" if rgb.shape[:2] == tuple(full_shape) else "tile"
        return [{**r, "emb": e, "origin": origin} for r, e in zip(rows, emb)]


# ---------------------------------------------------------------- local app report and page section
def photo_summary(raw: dict) -> dict | None:
    """Report block from predictions.json + the T4 code per garment (present only when the flag is on)."""
    block = raw.get("experimental_t4_subtype")
    if not isinstance(block, dict):
        return None
    garments = []
    for det in raw.get("detections") or []:
        t4 = det.get("experimental_t4_subtype")
        if isinstance(t4, dict):
            garments.append({"instance_index": det["instance_index"], "parent": det["class_name"], **t4})
    if block.get("status") == "available" and len(garments) != len(raw.get("detections") or []):
        block = {**block, "status": "unavailable", "reason": "INSTANCE_MISMATCH"}
        garments = []
    return {**block, "garments": garments}


STATUS_TR = {"available": "available", "unavailable": "unavailable"}
# src/local_app/photo_result_bridge.py: explanation of the garment card with no subtype model.
NO_SUBTYPE_TEXT = "The subtype model was not run on this photo; the parent class is shown."
T4_POINTER_TEXT = ("The default subtype model was not run; the parent class is shown. "
                   "The experimental T4 subtype code is in the EXPERIMENTAL · T4 section at the end of the page.")


def _pct(p: float) -> str:
    return f"{100 * p:.0f}%"


def render_section(summary: dict | None) -> str:
    """Read-only EXPERIMENTAL section appended below the panel (escaped HTML)."""
    if not summary:
        return ""
    from html import escape
    head = ('<section class="shared" id="t4Experimental"><div class="tabhead"><div><b>EXPERIMENTAL · T4 subtype '
            '(optional)</b><div class="muted" style="font-size:11px">' + escape(summary.get("notice") or NOTICE)
            + '</div></div><span class="pill" data-status="' + escape(str(summary.get("status"))) + '">'
            + escape(STATUS_TR.get(summary.get("status"), str(summary.get("status")))) + "</span></div>")
    if summary.get("status") != "available":
        return head + ('<div class="review"><p class="muted">T4 stage unavailable ('
                       + escape(str(summary.get("reason"))) + '); the parent class applies.</p></div></section>')
    rows = "".join(
        "<tr><td>Garment #" + str(int(g["instance_index"]) + 1) + "</td><td>" + escape(g["parent"]) + "</td><td><b>"
        + escape(g["code"]) + '</b></td><td class="num">' + _pct(g["p"]) + "</td><td>"
        + escape(", ".join(f"{c} {_pct(p)}" for c, p in g["top3"][1:])) + "</td><td>" + escape(str(g.get("origin")))
        + "</td></tr>" for g in summary["garments"])
    if not rows:
        rows = '<tr><td colspan="6" class="muted">No garment detected.</td></tr>'
    return head + ('<div class="tablewrap"><table><thead><tr><th>Garment</th><th>RF8 parent</th><th>T4 code</th>'
                   '<th style="text-align:right">Head score</th><th>Other candidates</th><th>Origin</th></tr></thead><tbody>'
                   + rows + "</tbody></table></div></section>")


def inject_section(page: str, summary: dict | None) -> str:
    """Insert the section before the page footer; if there is no section the page is returned unchanged.

    While T4 was available, the "subtype model was not run" explanation on the garment card
    gave the impression that T4 had not run at all (12 November browser QA); only in this opt-in case
    does the card text point to the T4 section. Parent, score and mask texts are left untouched.
    """
    section = render_section(summary)
    marker = '<div class="footer">'
    if not section or marker not in page:
        return page
    if summary.get("status") == "available":
        page = page.replace(NO_SUBTYPE_TEXT, T4_POINTER_TEXT)
    return page.replace(marker, section + "\n " + marker, 1)
