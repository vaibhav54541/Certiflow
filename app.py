"""
VLE Scanner & Doc-Prep Suite
============================
An all-in-one document tool for CSC / Aaple Sarkar / MahaOnline VLE operators.

MAIN FLOW (Scan -> PDF):
    Upload JPEG photos  ->  auto-clean each like a scanner (Oken/CamScanner style:
    auto-crop edges, straighten, remove shadows, sharpen)  ->  combine into ONE PDF
    ->  compress under the portal's upload limit  ->  download.

PLUS:
    - Compress Image / Merge Files / Compress PDF  (standalone utilities)
    - Service Checklist          (NEW - what docs each certificate needs + size limits)
    - Daily document counter      (NEW - how many docs you prepared today)
    - Auto file naming            (NEW - Client_Service_Date.pdf)

It only FORMATS your clients' supporting documents for upload.
It never creates, alters, or touches any government certificate or barcode.

Run with:   python -m streamlit run app.py
"""

import io
import json
import zipfile
import datetime as dt

import cv2
import numpy as np
from PIL import Image, ImageOps
from pypdf import PdfReader, PdfWriter
import fitz  # PyMuPDF
import streamlit as st

# --------------------------------------------------------------------------
# Portal limits (operator can override anywhere with "Custom")
# --------------------------------------------------------------------------
IMG_PRESETS = {"Photo (max 100 KB)": 100, "Signature (max 50 KB)": 50,
               "Document image (max 500 KB)": 500, "Custom": None}
PDF_PRESETS = {"PDF (max 500 KB)": 500, "PDF (max 1 MB)": 1024,
               "PDF (max 2 MB)": 2048, "Custom": None}

# --------------------------------------------------------------------------
# NEW: Service catalogue (editable defaults). MahaOnline now lists 1000+ services;
# this is config-driven, so you add a service by adding one entry here -- no code change.
# Document lists are TYPICAL requirements; always re-check the portal for the live list.
# --------------------------------------------------------------------------
SERVICES = {
    "Caste Certificate": {
        "pdf_limit_kb": 500,
        "docs": ["ID proof (Aadhaar/PAN)", "Address proof", "Caste proof of father/relative",
                 "School leaving certificate", "Self-declaration", "Affidavit", "Photo"],
    },
    "Income Certificate": {
        "pdf_limit_kb": 500,
        "docs": ["ID proof (Aadhaar)", "Address proof", "Income proof / Talathi report",
                 "Ration card", "Self-declaration", "Photo"],
    },
    "Domicile Certificate": {
        "pdf_limit_kb": 500,
        "docs": ["ID proof", "Address proof", "Birth proof", "School leaving certificate",
                 "Self-declaration"],
    },
    "EWS Certificate": {
        "pdf_limit_kb": 500,
        "docs": ["ID proof", "Income proof", "Property details", "Self-declaration"],
    },
    "Non-Creamy Layer (NCL)": {
        "pdf_limit_kb": 500,
        "docs": ["Caste certificate", "Income proof (last 3 years)", "Self-declaration", "Photo"],
    },
    "Senior Citizen Certificate": {
        "pdf_limit_kb": 500,
        "docs": ["Age proof", "ID proof", "Address proof", "Photo"],
    },
    "Solvency Certificate": {
        "pdf_limit_kb": 1024,
        "docs": ["Property documents / 7-12 extract", "Income proof", "CA certificate", "ID proof"],
    },
    "DBT / Scholarship": {
        "pdf_limit_kb": 500,
        "docs": ["Aadhaar", "Caste certificate", "Income certificate", "Bank passbook",
                 "Previous year marksheet", "Bonafide certificate", "Photo"],
    },
    "Other / General": {"pdf_limit_kb": 500, "docs": ["(varies by service)"]},
}

STATS_FILE = "docprep_stats.json"

# --------------------------------------------------------------------------
# Scanner engine (Oken / CamScanner style cleanup)
# --------------------------------------------------------------------------
def _order_pts(pts):
    r = np.zeros((4, 2), np.float32)
    s = pts.sum(1); d = np.diff(pts, axis=1)
    r[0] = pts[np.argmin(s)]; r[2] = pts[np.argmax(s)]
    r[1] = pts[np.argmin(d)]; r[3] = pts[np.argmax(d)]
    return r


def auto_crop(bgr):
    """Find the document's 4 corners and flatten it. Falls back to original if none found."""
    h, w = bgr.shape[:2]
    ratio = 1000.0 / max(h, w)
    small = cv2.resize(bgr, (int(w * ratio), int(h * ratio)))
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 40, 120), np.ones((3, 3), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
    page = None
    for c in cnts:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.contourArea(c) > 0.25 * small.shape[0] * small.shape[1]:
            page = approx.reshape(4, 2) / ratio
            break
    if page is None:
        return bgr, False
    rect = _order_pts(page)
    tl, tr, br, bl = rect
    maxW = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    maxH = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.float32([[0, 0], [maxW - 1, 0], [maxW - 1, maxH - 1], [0, maxH - 1]])
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(bgr, M, (maxW, maxH)), True


def _shadow_remove(gray):
    bg = cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 21)
    diff = 255 - cv2.absdiff(gray, bg)
    return cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)


def _enhance(bgr, mode):
    if mode == "Color (enhanced)":
        out = cv2.merge([_shadow_remove(bgr[:, :, i]) for i in range(3)])
        return cv2.detailEnhance(out, sigma_s=8, sigma_r=0.15)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    norm = _shadow_remove(gray)
    if mode == "Grayscale (scan)":
        return cv2.cvtColor(cv2.createCLAHE(2.0, (8, 8)).apply(norm), cv2.COLOR_GRAY2BGR)
    if mode == "Black & White (text)":
        bw = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 21, 12)
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
    return bgr  # "Original"


def scan_image(in_bytes, mode="Color (enhanced)", do_crop=True):
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(in_bytes))).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    cropped = False
    if do_crop:
        bgr, cropped = auto_crop(bgr)
    out = _enhance(bgr, mode)
    _, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return enc.tobytes(), cropped


def manual_fix(in_bytes, trim_l, trim_r, trim_t, trim_b, rotate_deg, mode):
    """Manual fallback: straighten by an angle, trim each edge by %, then enhance."""
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(in_bytes))).convert("RGB")
    if rotate_deg:
        pil = pil.rotate(-rotate_deg, expand=True, fillcolor=(255, 255, 255), resample=Image.BICUBIC)
    w, h = pil.size
    box = (int(w * trim_l / 100), int(h * trim_t / 100),
           int(w * (1 - trim_r / 100)), int(h * (1 - trim_b / 100)))
    if box[2] > box[0] and box[3] > box[1]:
        pil = pil.crop(box)
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    out = _enhance(bgr, mode)
    _, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return enc.tobytes()


# --------------------------------------------------------------------------
# Doc utilities
# --------------------------------------------------------------------------
def compress_image(in_bytes, target_kb, max_dim=None):
    img = Image.open(io.BytesIO(in_bytes))
    if img.mode in ("RGBA", "P", "LA"):
        img = img.convert("RGB")
    if max_dim:
        img.thumbnail((max_dim, max_dim), Image.LANCZOS)
    target = target_kb * 1024
    scale = 1.0
    work = img
    for _ in range(12):
        if scale < 1.0:
            w, h = img.size
            work = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        lo, hi, best = 20, 95, None
        while lo <= hi:
            q = (lo + hi) // 2
            buf = io.BytesIO()
            work.save(buf, "JPEG", quality=q, optimize=True)
            if buf.tell() <= target:
                best = buf.getvalue(); lo = q + 1
            else:
                hi = q - 1
        if best is not None:
            return best
        scale *= 0.85
    buf = io.BytesIO(); work.save(buf, "JPEG", quality=20, optimize=True)
    return buf.getvalue()


def images_to_pdf(list_of_bytes):
    imgs = []
    for b in list_of_bytes:
        im = Image.open(io.BytesIO(b))
        if im.mode in ("RGBA", "P", "LA"):
            im = im.convert("RGB")
        imgs.append(im)
    buf = io.BytesIO()
    imgs[0].save(buf, "PDF", save_all=True, append_images=imgs[1:])
    return buf.getvalue()


def merge_files(named_bytes):
    writer = PdfWriter()
    for name, b in named_bytes:
        if name.lower().endswith(".pdf"):
            for p in PdfReader(io.BytesIO(b)).pages:
                writer.add_page(p)
        else:
            for p in PdfReader(io.BytesIO(images_to_pdf([b]))).pages:
                writer.add_page(p)
    out = io.BytesIO(); writer.write(out)
    return out.getvalue()


def compress_pdf(in_bytes, target_kb):
    target = target_kb * 1024
    last = in_bytes
    for dpi in (150, 120, 100, 80, 60):
        for q in (70, 55, 45, 35, 25):
            src = fitz.open(stream=in_bytes, filetype="pdf")
            out = fitz.open()
            for pg in src:
                pix = pg.get_pixmap(dpi=dpi)
                im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                jb = io.BytesIO(); im.save(jb, "JPEG", quality=q, optimize=True)
                r = out.new_page(width=pg.rect.width, height=pg.rect.height)
                r.insert_image(r.rect, stream=jb.getvalue())
            last = out.tobytes(deflate=True)
            if len(last) <= target:
                return last, True
    return last, False


def kb(n):
    return f"{n / 1024:.1f} KB"


# ---- daily counter (saved locally next to the app) ----
def _load_stats():
    try:
        with open(STATS_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def bump_count(n=1):
    stats = _load_stats()
    today = dt.date.today().isoformat()
    stats[today] = stats.get(today, 0) + n
    try:
        with open(STATS_FILE, "w") as f:
            json.dump(stats, f)
    except Exception:
        pass
    return stats[today]


def today_count():
    return _load_stats().get(dt.date.today().isoformat(), 0)


def safe_name(s):
    keep = "".join(c if c.isalnum() or c in " -_" else "" for c in s).strip().replace(" ", "_")
    return keep or "document"


# ==========================================================================
# UI
# ==========================================================================
st.set_page_config(page_title="VLE Scanner & Doc-Prep", page_icon="🖨️", layout="centered")

with st.sidebar:
    st.header("📊 Today")
    st.metric("Documents prepared", today_count())
    st.caption("Counts every PDF/scan you finish today. Saved on this laptop only.")
    st.divider()
    st.caption("Tip: pick the service first — it sets the right size limit and shows "
               "exactly which documents that certificate needs.")

st.title("🖨️ VLE Scanner & Doc-Prep")
st.caption("Scan, clean, combine and compress client documents for Aaple Sarkar / MahaOnline.")

tab_scan, tab_manual, tab_img, tab_merge, tab_pdf, tab_list = st.tabs(
    ["📷 Scan → PDF", "✂️ Manual Fix", "🗜️ Compress Image", "🔗 Merge Files",
     "📉 Compress PDF", "📋 Service Checklist"]
)

# ---- FLAGSHIP: Scan -> clean -> PDF -> compress ----
with tab_scan:
    st.subheader("Photos → clean scan → one PDF")

    c1, c2 = st.columns(2)
    with c1:
        service = st.selectbox("Service (sets size limit + checklist)", list(SERVICES.keys()))
    with c2:
        client = st.text_input("Client name (for the file name)", "")

    svc = SERVICES[service]
    with st.expander(f"📋 Documents usually needed for {service}", expanded=False):
        for d in svc["docs"]:
            st.write("• " + d)
        st.caption("Typical list — always confirm against the live portal.")

    files = st.file_uploader("Upload JPEG/PNG photos (in page order)",
                             type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="s_files")

    c3, c4 = st.columns(2)
    with c3:
        mode = st.selectbox("Scan style",
                            ["Color (enhanced)", "Grayscale (scan)", "Black & White (text)", "Original"])
    with c4:
        autocrop = st.checkbox("Auto-crop & straighten edges", value=True)

    limit = st.number_input("Final PDF size limit (KB)", 50, 10000, svc["pdf_limit_kb"])

    if files and st.button("🚀 Make clean PDF", type="primary", key="s_go"):
        with st.spinner("Cleaning pages and building PDF…"):
            cleaned, crops = [], 0
            for f in files:
                img, cr = scan_image(f.read(), mode, autocrop)
                cleaned.append(img); crops += int(cr)
            pdf = images_to_pdf(cleaned)
            pdf, ok = compress_pdf(pdf, limit)
        fname = f"{safe_name(client) if client else 'document'}_{safe_name(service)}_{dt.date.today().isoformat()}.pdf"
        n = bump_count(1)
        st.success(f"Done — {len(files)} page(s), {crops} auto-cropped, final {kb(len(pdf))} "
                   f"{'✅ under limit' if ok else '⚠️ could not reach limit'}")
        st.download_button("⬇️ Download PDF", pdf, file_name=fname, mime="application/pdf", key="s_dl")
        st.caption(f"Saved file name: **{fname}**  •  Documents prepared today: **{n}**")

# ---- Manual Fix: for pages where auto-crop wasn't perfect ----
with tab_manual:
    st.subheader("Manually fix one tricky page")
    st.caption("Use this when a page was curled/angled and auto-crop kept some background. "
               "Adjust the sliders and watch the live preview.")
    f = st.file_uploader("Upload one photo", type=["jpg", "jpeg", "png"], key="mf_file")
    if f:
        raw = f.read()
        mode = st.selectbox("Scan style",
                            ["Color (enhanced)", "Grayscale (scan)", "Black & White (text)", "Original"],
                            key="mf_mode")
        rot = st.slider("Straighten / rotate (°)", -180, 180, 0, key="mf_rot")
        st.caption("Trim each edge inward to cut away background:")
        cL, cR = st.columns(2)
        with cL:
            tl = st.slider("Trim left %", 0, 45, 0, key="mf_l")
            tt = st.slider("Trim top %", 0, 45, 0, key="mf_t")
        with cR:
            tr = st.slider("Trim right %", 0, 45, 0, key="mf_r")
            tb = st.slider("Trim bottom %", 0, 45, 0, key="mf_b")
        fixed = manual_fix(raw, tl, tr, tt, tb, rot, mode)
        st.image(fixed, caption="Live preview", use_container_width=True)
        cD1, cD2 = st.columns(2)
        with cD1:
            st.download_button("⬇️ Download image", fixed, file_name=f"fixed_{f.name.rsplit('.',1)[0]}.jpg",
                               mime="image/jpeg", key="mf_dl_img")
        with cD2:
            if st.button("⬇️ Make this a 1-page PDF", key="mf_pdf_go"):
                pdf = images_to_pdf([fixed])
                bump_count(1)
                st.download_button("⬇️ Download PDF", pdf, file_name=f"fixed_{f.name.rsplit('.',1)[0]}.pdf",
                                   mime="application/pdf", key="mf_dl_pdf")
        st.caption("Tip: fix the page here, download it, then add it in the Merge tab with your other pages.")

# ---- utility: compress image ----
with tab_img:
    st.subheader("Compress a single image")
    files = st.file_uploader("Upload image(s)", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True, key="i_files")
    preset = st.selectbox("Target size", list(IMG_PRESETS.keys()), key="i_preset")
    target = IMG_PRESETS[preset] or st.number_input("Target (KB)", 5, 5000, 100, key="i_custom")
    if files and st.button("Compress", key="i_go"):
        outs = [(f.name, raw := f.read(), compress_image(raw, target)) for f in files]
        for name, raw, out in outs:
            ok = len(out) <= target * 1024
            st.write(f"**{name}** — {kb(len(raw))} → {kb(len(out))} {'✅' if ok else '⚠️'}")
            st.download_button(f"⬇️ {name}", out, file_name=f"compressed_{name.rsplit('.',1)[0]}.jpg",
                               mime="image/jpeg", key=f"i_dl_{name}")
        if len(outs) > 1:
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w") as z:
                for name, _, out in outs:
                    z.writestr(f"compressed_{name.rsplit('.',1)[0]}.jpg", out)
            st.download_button("⬇️ Download ALL (ZIP)", zbuf.getvalue(),
                               file_name="compressed.zip", mime="application/zip", key="i_zip")

# ---- utility: merge ----
with tab_merge:
    st.subheader("Merge PDFs & images into one")
    files = st.file_uploader("Upload files in order", type=["pdf", "jpg", "jpeg", "png"],
                             accept_multiple_files=True, key="m_files")
    if files and st.button("Merge", key="m_go"):
        merged = merge_files([(f.name, f.read()) for f in files])
        bump_count(1)
        st.success(f"Merged {len(files)} file(s) — {kb(len(merged))}")
        st.download_button("⬇️ Download merged PDF", merged, file_name="merged.pdf",
                           mime="application/pdf", key="m_dl")

# ---- utility: compress pdf ----
with tab_pdf:
    st.subheader("Shrink a heavy PDF")
    f = st.file_uploader("Upload a PDF", type=["pdf"], key="p_file")
    preset = st.selectbox("Target size", list(PDF_PRESETS.keys()), key="p_preset")
    target = PDF_PRESETS[preset] or st.number_input("Target (KB)", 50, 10000, 500, key="p_custom")
    if f and st.button("Compress PDF", key="p_go"):
        raw = f.read()
        out, ok = compress_pdf(raw, target)
        st.write(f"{kb(len(raw))} → {kb(len(out))} {'✅' if ok else '⚠️'}")
        st.download_button("⬇️ Download", out, file_name=f"small_{f.name}",
                           mime="application/pdf", key="p_dl")

# ---- reference: service checklist ----
with tab_list:
    st.subheader("📋 Service document checklists")
    st.caption("Quick reference of what each certificate usually needs and its file-size limit. "
               "These are editable defaults inside the app — confirm against the live portal.")
    pick = st.selectbox("Choose a service", list(SERVICES.keys()), key="l_pick")
    info = SERVICES[pick]
    st.write(f"**PDF size limit:** {info['pdf_limit_kb']} KB")
    st.write("**Documents:**")
    for d in info["docs"]:
        st.write("• " + d)

st.divider()
st.caption("This tool only formats supporting documents for upload. "
           "Certificates are issued only through the official MahaOnline portal.")
