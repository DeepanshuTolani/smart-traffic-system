"""
Run this script ONCE from your traffic-detection folder:
    python fix_app_root.py

It patches app/app.py to serve templates/index.html at the root route.
"""
import re, shutil, pathlib

app_path = pathlib.Path("app/app.py")
if not app_path.exists():
    print("ERROR: app/app.py not found. Run from traffic-detection folder.")
    exit(1)

src = app_path.read_text(encoding="utf-8")
backup = app_path.with_suffix(".py.bak")
shutil.copy(app_path, backup)
print(f"Backup saved → {backup}")

# ── 1. Ensure Jinja2 + HTMLResponse imports exist ──────────────────────────
if "Jinja2Templates" not in src:
    src = src.replace(
        "from fastapi import",
        "from fastapi.templating import Jinja2Templates\nfrom fastapi import",
        1,
    )
    print("✓ Added Jinja2Templates import")

if "StaticFiles" not in src:
    src = src.replace(
        "from fastapi import",
        "from fastapi.staticfiles import StaticFiles\nfrom fastapi import",
        1,
    )
    print("✓ Added StaticFiles import")

if "HTMLResponse" not in src:
    src = src.replace(
        "from fastapi.responses import",
        "from fastapi.responses import HTMLResponse,",
        1,
    )
    if "from fastapi.responses import" not in src:
        src = "from fastapi.responses import HTMLResponse\n" + src
    print("✓ Added HTMLResponse import")

# ── 2. Mount templates after app creation ─────────────────────────────────
templates_setup = '''
# ── Serve frontend ─────────────────────────────────────────────────────────
import os as _os
_TEMPLATES_DIR = _os.path.join(_os.path.dirname(__file__), "..", "templates")
if _os.path.isdir(_TEMPLATES_DIR):
    templates = Jinja2Templates(directory=_TEMPLATES_DIR)

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_frontend(request: Request):
    idx = _os.path.join(_TEMPLATES_DIR, "index.html")
    if _os.path.isfile(idx):
        return HTMLResponse(open(idx, encoding="utf-8").read())
    return HTMLResponse("<h2>Place index.html in templates/ folder</h2>", status_code=200)
# ───────────────────────────────────────────────────────────────────────────
'''

# Only inject if not already done
if "serve_frontend" not in src:
    # Insert right after app = FastAPI(...) block ends
    insert_after = re.search(r'(app\s*=\s*FastAPI\([^)]*\))', src, re.DOTALL)
    if insert_after:
        pos = insert_after.end()
        src = src[:pos] + "\n" + templates_setup + src[pos:]
        print("✓ Injected serve_frontend route")
    else:
        # Fallback: append to file
        src += "\n" + templates_setup
        print("✓ Appended serve_frontend route")
else:
    print("⚠ serve_frontend already present — skipping injection")

# ── 3. Ensure Request is imported ─────────────────────────────────────────
if "Request" not in src:
    src = src.replace(
        "from fastapi import",
        "from fastapi import Request,",
        1,
    )
    print("✓ Added Request import")

# ── 4. Remove the old JSON root if it exists ──────────────────────────────
old_root = re.search(
    r'@app\.get\s*\(\s*["\']\/["\'].*?\ndef\s+\w+.*?(?=\n@|\nclass |\Z)',
    src, re.DOTALL
)
# Only remove if it's the JSON stub (not our new one)
src_no_stub = re.sub(
    r'@app\.get\s*\(\s*["\']\/["\'][^)]*\)\s*\nasync def root\(\).*?return \{[^}]+\}',
    '', src, flags=re.DOTALL
)
if src_no_stub != src:
    src = src_no_stub
    print("✓ Removed old JSON root route")

app_path.write_text(src, encoding="utf-8")
print(f"\n✅ app/app.py patched successfully!")
print("Now restart your server:")
print("   uvicorn app.app:app --host 0.0.0.0 --port 8000 --reload")