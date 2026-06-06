# VLE Scanner & Doc-Prep Suite

An all-in-one document tool for CSC / Aaple Sarkar / MahaOnline VLE operators.

## Main flow — Scan → PDF (the tab you'll live in)
1. Pick the **service** (Caste, Income, Domicile, EWS, NCL, Senior, Solvency, DBT/Scholarship…).
   It auto-sets the size limit and shows which documents that certificate usually needs.
2. Type the **client name** (used for the file name).
3. Upload the **JPEG/PNG photos** in page order.
4. Choose a **scan style** — Color (enhanced) / Grayscale / Black & White / Original.
5. Hit **Make clean PDF**. The app auto-crops & straightens each page like Oken/CamScanner,
   removes shadows, combines everything into ONE PDF, and compresses it under the limit.
6. Download. File is auto-named `Client_Service_Date.pdf`.

## Other tabs
- **Compress Image** — single photo/signature to an exact KB (with ZIP for batches)
- **Merge Files** — mix PDFs + images into one document
- **Compress PDF** — shrink a heavy scanned PDF
- **Service Checklist** — quick reference of documents + size limits per service

## Daily counter
The sidebar shows how many documents you've prepared today. It's saved locally in
`docprep_stats.json` next to the app — nothing leaves your laptop.

> This tool only **formats supporting documents** for upload. It never creates, alters,
> or touches any government certificate or barcode — certificates come only from MahaOnline.

---

## Setup (one time)
1. Install Python 3.9+ from https://python.org (tick **Add Python to PATH**).
2. Open Command Prompt in this folder and run:
   ```
   python -m pip install -r requirements.txt
   ```

## Run it (every time)
```
python -m streamlit run app.py
```
Browser opens at http://localhost:8501. Close the Command Prompt window to stop it.

---

## Editing the service list
Open `app.py`, find the `SERVICES = {...}` block near the top, and add/edit entries.
Each one is just a name, a `pdf_limit_kb`, and a `docs` list. No other code changes needed —
this is how you grow it as MahaOnline adds services.

## Build roadmap
- [x] Document-prep engine
- [x] Scanner cleanup + Scan→PDF pipeline
- [x] Service checklists + daily counter + auto file naming
- [ ] Client Master + auto-fill (enter Aadhaar/PAN/address once, reuse everywhere)
- [ ] Application tracker + billing
- [ ] WhatsApp reminders
