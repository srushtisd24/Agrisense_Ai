"""
AgriSense AI — FastAPI Backend
Run: uvicorn main:app --reload --port 8000
"""

import os
import logging
from pathlib import Path
from datetime import datetime

# ─── Load .env before everything else ────────────────────────────────────────
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse

from routers import detection, forecast, recommend

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info("✅ AgriSense AI starting — local models only (no external API)")

app = FastAPI(
    title="AgriSense AI API",
    description="Plant Disease Detection, Crop Forecasting & AI Recommendations",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(detection.router,  tags=["Disease Detection"])
app.include_router(forecast.router,   tags=["Forecasting"])
app.include_router(recommend.router,  tags=["Recommendations"])

# ─── Serve Frontend Static Files ─────────────────────────────────────────────
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

# Serve all static assets under /static
if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
if (FRONTEND_DIR / "css").is_dir():
    app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
if (FRONTEND_DIR / "js").is_dir():
    app.mount("/js",  StaticFiles(directory=str(FRONTEND_DIR / "js")),  name="js")

# ─── Health ───────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    key_ok = bool(os.environ.get("ANTHROPIC_API_KEY", ""))
    return {
        "status": "healthy",
        
        "engine": "CNN + LSTM + Local RAG",
    }

# ─── PDF Report Generation ────────────────────────────────────────────────────
@app.post("/report", summary="Generate downloadable HTML/PDF report")
async def generate_report(request: Request):
    """
    Accepts JSON body with detection, forecast, recommendation data.
    Returns a print-ready HTML page that the browser can Save as PDF.
    """
    body = await request.json()

    detection_data    = body.get("detection", {})
    forecast_data     = body.get("forecast", {})
    recommendation_data = body.get("recommendation", {})
    generated_at      = datetime.now().strftime("%B %d, %Y at %H:%M")

    # ── Detection block ──
    det_html = ""
    if detection_data:
        disease  = detection_data.get("disease", "—")
        crop     = detection_data.get("crop", "—")
        severity = detection_data.get("severity", "—")
        conf     = detection_data.get("confidence", 0)
        conf_pct = f"{conf*100:.1f}%" if conf else "—"

        sev_color = {"healthy": "#22c55e", "mild": "#f59e0b", "moderate": "#f97316", "severe": "#ef4444"}.get(severity.lower(), "#6b7280")

        preds_html = ""
        for p in detection_data.get("top_predictions", []):
            pct = round(p.get("confidence", 0) * 100, 1)
            preds_html += f"""
            <div style="margin-bottom:8px;">
              <div style="display:flex;justify-content:space-between;font-size:12px;color:#374151;margin-bottom:3px;">
                <span>{p.get('label','')}</span><span>{pct}%</span>
              </div>
              <div style="background:#e5e7eb;border-radius:4px;height:8px;">
                <div style="background:#16a34a;width:{pct}%;height:8px;border-radius:4px;"></div>
              </div>
            </div>"""

        det_html = f"""
        <div class="section">
          <h2>🔬 Disease Detection</h2>
          <div class="grid2">
            <div class="info-box">
              <div class="label">Detected Disease</div>
              <div class="value">{disease}</div>
            </div>
            <div class="info-box">
              <div class="label">Crop / Plant</div>
              <div class="value">{crop}</div>
            </div>
            <div class="info-box">
              <div class="label">Severity</div>
              <div class="value" style="color:{sev_color};font-weight:700;">{severity}</div>
            </div>
            <div class="info-box">
              <div class="label">Confidence</div>
              <div class="value">{conf_pct}</div>
            </div>
          </div>
          {f'<h3>Top Predictions</h3>{preds_html}' if preds_html else ''}
        </div>"""

    # ── Forecast block ──
    fc_html = ""
    if forecast_data:
        kpis = forecast_data.get("kpis", [])
        kpi_html = "".join(f"""
          <div class="info-box">
            <div class="label">{k.get('label','')}</div>
            <div class="value">{k.get('value','')}</div>
          </div>""" for k in kpis)

        fc_html = f"""
        <div class="section">
          <h2>📈 Crop Forecast</h2>
          <p style="color:#6b7280;font-size:13px;margin-bottom:12px;">
            Crop: <strong>{forecast_data.get('crop','—')}</strong> &nbsp;|&nbsp;
            Region: <strong>{forecast_data.get('region','—')}</strong> &nbsp;|&nbsp;
            Season: <strong>{forecast_data.get('season','—')}</strong> &nbsp;|&nbsp;
            Window: <strong>{forecast_data.get('forecast_days','—')} days</strong>
          </p>
          <div class="grid2">{kpi_html}</div>
        </div>"""

    # ── Recommendations block ──
    rec_html = ""
    if recommendation_data:
        def list_html(items):
            if not items:
                return "<p style='color:#9ca3af;font-size:13px;'>No data available.</p>"
            return "<ul>" + "".join(f"<li>{i}</li>" for i in items) + "</ul>"

        sources_html = " ".join(
            f'<span class="tag">{s}</span>'
            for s in recommendation_data.get("sources", [])
        )

        rag_ans = recommendation_data.get("rag_answer")
        rag_block = f'<div class="rag-box"><strong>RAG Answer:</strong><br>{rag_ans}</div>' if rag_ans else ""

        rec_html = f"""
        <div class="section">
          <h2>💡 Treatment Recommendations</h2>
          {rag_block}
          <h3>Treatment Steps</h3>
          {list_html(recommendation_data.get('treatment', []))}
          <h3>Prevention Measures</h3>
          {list_html(recommendation_data.get('prevention', []))}
          <h3>Organic Methods</h3>
          {list_html(recommendation_data.get('organic', []))}
          <div style="margin-top:16px;">
            <span style="font-size:12px;color:#6b7280;font-weight:600;">SOURCES:</span>
            {sources_html}
          </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>AgriSense AI — Report</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #f9fafb; color: #111827; padding: 32px; }}
  .page {{ max-width: 800px; margin: 0 auto; background: #fff; border-radius: 12px; box-shadow: 0 2px 16px rgba(0,0,0,0.08); padding: 40px; }}
  .header {{ border-bottom: 3px solid #16a34a; padding-bottom: 20px; margin-bottom: 28px; display:flex; justify-content:space-between; align-items:flex-end; }}
  .logo {{ font-size: 22px; font-weight: 800; color: #15803d; letter-spacing: -0.5px; }}
  .logo em {{ color: #4ade80; }}
  .meta {{ font-size: 12px; color: #9ca3af; text-align: right; }}
  .section {{ margin-bottom: 32px; border: 1px solid #e5e7eb; border-radius: 10px; padding: 24px; }}
  .section h2 {{ font-size: 16px; font-weight: 700; color: #15803d; margin-bottom: 16px; padding-bottom: 8px; border-bottom: 1px solid #f0fdf4; }}
  .section h3 {{ font-size: 13px; font-weight: 600; color: #374151; margin: 16px 0 8px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .info-box {{ background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 8px; padding: 12px 16px; }}
  .label {{ font-size: 11px; font-weight: 600; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 4px; }}
  .value {{ font-size: 18px; font-weight: 700; color: #111827; }}
  ul {{ padding-left: 20px; }}
  li {{ font-size: 13px; color: #374151; line-height: 1.7; }}
  .tag {{ display: inline-block; background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 20px; padding: 3px 10px; font-size: 11px; color: #16a34a; margin: 3px 3px 0 0; }}
  .rag-box {{ background: #fffbeb; border: 1px solid #fde68a; border-radius: 8px; padding: 14px 16px; margin-bottom: 16px; font-size: 13px; color: #92400e; line-height: 1.6; }}
  .footer {{ text-align: center; margin-top: 32px; padding-top: 20px; border-top: 1px solid #e5e7eb; font-size: 11px; color: #9ca3af; }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    .page {{ box-shadow: none; border-radius: 0; }}
  }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div>
      <div class="logo">⬡ AgriSense <em>AI</em></div>
      <div style="font-size:12px;color:#6b7280;margin-top:4px;">Plant Disease Intelligence Report</div>
    </div>
    <div class="meta">
      Generated: {generated_at}<br/>
      AgriSense AI v2.0 — CNN · LSTM · RAG
    </div>
  </div>

  {det_html}
  {fc_html}
  {rec_html}

  <div class="footer">
    AgriSense AI — Empowering farmers with intelligent crop health insights.<br/>
    This report is generated by AI and should be verified with a qualified agronomist.
  </div>
</div>

<script>
  // Auto-trigger print dialog when opened in new tab
  window.onload = () => window.print();
</script>
</body>
</html>"""

    return HTMLResponse(content=html, media_type="text/html")


# ════════════════════════════════════════════════════════════════
# AUTH ROUTES
# ════════════════════════════════════════════════════════════════
import json, hashlib, time, random
from fastapi import Body

# In-memory user store (swap for a real DB in production)
_users_db: dict = {}
_otp_store: dict = {}

def hash_pwd(p: str) -> str:
    return hashlib.sha256(p.encode()).hexdigest()

def make_user_response(user: dict) -> dict:
    return {"email": user["email"], "fname": user["fname"], "lname": user["lname"],
            "phone": user.get("phone", "")}


@app.post("/auth/register", summary="Register new user")
async def auth_register(body: dict = Body(...)):
    email = body.get("email", "").lower().strip()
    pwd   = body.get("password", "")
    fname = body.get("first_name", "").strip()
    lname = body.get("last_name", "").strip()
    phone = body.get("phone", "").strip()

    if not email or not pwd or not fname:
        return JSONResponse({"success": False, "message": "Email, password and first name are required."}, status_code=400)
    if not "@" in email:
        return JSONResponse({"success": False, "message": "Invalid email address."}, status_code=400)
    if email in _users_db:
        return JSONResponse({"success": False, "message": "An account with this email already exists."}, status_code=409)
    if len(pwd) < 8:
        return JSONResponse({"success": False, "message": "Password must be at least 8 characters."}, status_code=400)

    _users_db[email] = {
        "email": email, "fname": fname, "lname": lname,
        "phone": phone, "pwd_hash": hash_pwd(pwd),
        "created_at": time.time()
    }
    logger.info(f"[Auth] New user registered: {email}")
    user = _users_db[email]
    return {"success": True, "message": f"Welcome to AgriSense, {fname}!",
            "user": make_user_response(user)}


@app.post("/auth/login", summary="Login with email + password")
async def auth_login(body: dict = Body(...)):
    email = body.get("email", "").lower().strip()
    pwd   = body.get("password", "")

    # Built-in demo account
    if email == "demo@agrisense.ai" and pwd == "Demo@1234":
        return {"success": True, "message": "Welcome back, Demo User!",
                "user": {"email": email, "fname": "Demo", "lname": "User", "phone": ""}}

    user = _users_db.get(email)
    if not user or user["pwd_hash"] != hash_pwd(pwd):
        return JSONResponse({"success": False, "message": "Invalid email or password."}, status_code=401)

    logger.info(f"[Auth] Login: {email}")
    return {"success": True, "message": f"Welcome back, {user['fname']}!",
            "user": make_user_response(user)}


@app.post("/auth/send-otp", summary="Send OTP for password reset")
async def auth_send_otp(body: dict = Body(...)):
    email = body.get("email", "").lower().strip()
    if not email or "@" not in email:
        return JSONResponse({"success": False, "message": "Valid email required."}, status_code=400)

    otp = str(random.randint(100000, 999999))
    _otp_store[email] = {"otp": otp, "expires": time.time() + 600}
    logger.info(f"[Auth] OTP for {email}: {otp}")
    # In production: integrate SMTP/SendGrid to email the OTP
    return {"success": True, "message": f"OTP sent to {email}.",
            "demo_otp": otp}   # ← remove in production!


@app.post("/auth/verify-otp", summary="Verify OTP")
async def auth_verify_otp(body: dict = Body(...)):
    email = body.get("email", "").lower().strip()
    otp   = body.get("otp", "").strip()
    record = _otp_store.get(email)
    if not record:
        return JSONResponse({"success": False, "message": "No OTP found. Request a new one."}, status_code=400)
    if time.time() > record["expires"]:
        _otp_store.pop(email, None)
        return JSONResponse({"success": False, "message": "OTP expired. Request a new one."}, status_code=400)
    if record["otp"] != otp:
        return JSONResponse({"success": False, "message": "Incorrect OTP. Try again."}, status_code=400)
    return {"success": True, "message": "OTP verified successfully."}


@app.post("/auth/reset-password", summary="Reset password after OTP verified")
async def auth_reset_password(body: dict = Body(...)):
    email   = body.get("email", "").lower().strip()
    otp     = body.get("otp", "").strip()
    new_pwd = body.get("new_password", "")
    record  = _otp_store.get(email)

    if not record or record["otp"] != otp:
        return JSONResponse({"success": False, "message": "Invalid or expired OTP."}, status_code=400)
    if len(new_pwd) < 8:
        return JSONResponse({"success": False, "message": "Password must be at least 8 characters."}, status_code=400)

    if email in _users_db:
        _users_db[email]["pwd_hash"] = hash_pwd(new_pwd)
    _otp_store.pop(email, None)
    logger.info(f"[Auth] Password reset for: {email}")
    return {"success": True, "message": "Password reset successfully. You can now sign in."}


@app.get("/auth/me", summary="Get current user info (token-based stub)")
async def auth_me(request: Request):
    # Simple stub — in production use JWT tokens
    return {"success": True, "message": "Auth endpoint active."}


# ════════════════════════════════════════════════════════════════
# PAGE ROUTES  —  serve HTML files
# ════════════════════════════════════════════════════════════════

def _serve(filename: str):
    """Helper: serve an HTML file from the frontend directory."""
    path = FRONTEND_DIR / filename
    if path.exists():
        return FileResponse(str(path))
    return JSONResponse({"error": f"{filename} not found. Is the frontend folder in the right place?"}, status_code=404)


@app.get("/", include_in_schema=False)
async def root():
    """Root → redirect to login."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/login", status_code=302)


@app.get("/login",  include_in_schema=False)
@app.get("/signup", include_in_schema=False)
@app.get("/auth",   include_in_schema=False)
async def serve_auth():
    return _serve("auth.html")


@app.get("/dashboard", include_in_schema=False)
@app.get("/app",       include_in_schema=False)
async def serve_dashboard():
    return _serve("index.html")


# Catch-all for any other .html files in frontend
@app.get("/{filename:path}", include_in_schema=False)
async def serve_static(filename: str):
    # Only serve known safe extensions
    if any(filename.endswith(ext) for ext in [".html", ".css", ".js", ".png", ".jpg", ".ico", ".svg", ".webp"]):
        path = FRONTEND_DIR / filename
        if path.exists():
            return FileResponse(str(path))
    return JSONResponse({"detail": "Not Found"}, status_code=404)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
