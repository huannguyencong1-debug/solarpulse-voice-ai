"""Renders a mobile-first, print-to-PDF Solar PV + BESS Engineering Brief (/brief/<call_sid>)."""

from __future__ import annotations

from html import escape
from typing import Any

from app.solar_engine import format_currency_short


def _svg_single_line(sizing: dict[str, Any]) -> str:
    sz = sizing["sizing"]
    pr = sizing["production"]
    fn = sizing["financials"]
    rg = sizing["region"]
    bess_line = f"{sz['bess_kwh']:.0f} kWh ({sz['backup_hours']:.0f}h)" if sz["bess_kwh"] > 0 else "0 kWh (PV Only)"
    bess_sub = f"{sz['bess_modules']} LFP modules | 90% DoD" if sz["bess_kwh"] > 0 else "Battery-ready hybrid port"
    tariff_txt = (
        f"{int(rg['tariff_per_kwh']):,} VND/kWh"
        if rg["currency"] == "VND"
        else f"${rg['tariff_per_kwh']:.2f}/kWh"
    )
    lcoe_txt = (
        f"{int(round(fn['lcoe_per_kwh'])):,} VND/kWh"
        if rg["currency"] == "VND"
        else f"${fn['lcoe_per_kwh']:.3f}/kWh"
    )
    return f"""<svg viewBox="0 0 680 250" width="100%" xmlns="http://www.w3.org/2000/svg">
  <rect width="680" height="250" rx="10" fill="#0b1120" />
  <line x1="166" y1="84" x2="245" y2="84" stroke="#14b8a6" stroke-width="3" />
  <line x1="415" y1="84" x2="495" y2="84" stroke="#3b82f6" stroke-width="3" />
  <line x1="330" y1="134" x2="330" y2="170" stroke="#a78bfa" stroke-width="3" stroke-dasharray="5,4" />
  <line x1="578" y1="134" x2="578" y2="170" stroke="#f59e0b" stroke-width="3" />
  <rect x="18" y="34" width="148" height="100" rx="10" fill="#0f2928" stroke="#14b8a6" stroke-width="2" />
  <text x="92" y="58" fill="#5eead4" font-size="11" font-weight="700" text-anchor="middle">ROOFTOP PV ARRAY</text>
  <text x="92" y="88" fill="#ffffff" font-size="18" font-weight="800" text-anchor="middle">{sz['pv_kwp']} kWp</text>
  <text x="92" y="108" fill="#cbd5e1" font-size="10.5" text-anchor="middle">{sz['panel_count']} x {sz['panel_watts']}W TOPCon</text>
  <text x="92" y="124" fill="#94a3b8" font-size="9.5" text-anchor="middle">Roof: {sz['required_roof_m2']} m2 ({sz['required_roof_sqft']} sqft)</text>
  <rect x="245" y="34" width="170" height="100" rx="10" fill="#172554" stroke="#3b82f6" stroke-width="2" />
  <text x="330" y="58" fill="#93c5fd" font-size="11" font-weight="700" text-anchor="middle">HYBRID INVERTER</text>
  <text x="330" y="88" fill="#ffffff" font-size="18" font-weight="800" text-anchor="middle">{sz['inverter_kw']} kW AC</text>
  <text x="330" y="108" fill="#cbd5e1" font-size="10.5" text-anchor="middle">DC/AC Ratio: {sz['dc_ac_ratio']}</text>
  <text x="330" y="124" fill="#94a3b8" font-size="9.5" text-anchor="middle">MPPT + Rapid Shutdown</text>
  <rect x="495" y="34" width="166" height="100" rx="10" fill="#1e293b" stroke="#38bdf8" stroke-width="2" />
  <text x="578" y="58" fill="#7dd3fc" font-size="11" font-weight="700" text-anchor="middle">CRITICAL LOADS PANEL</text>
  <text x="578" y="88" fill="#ffffff" font-size="17" font-weight="800" text-anchor="middle">{sz['critical_load_kw']} kW crit</text>
  <text x="578" y="108" fill="#cbd5e1" font-size="10.5" text-anchor="middle">Self-use: {pr['self_consumption_pct']}%</text>
  <text x="578" y="124" fill="#94a3b8" font-size="9.5" text-anchor="middle">ATS Auto Backup Switch</text>
  <rect x="225" y="170" width="210" height="64" rx="10" fill="#231942" stroke="#a78bfa" stroke-width="2" />
  <text x="330" y="191" fill="#c4b5fd" font-size="10.5" font-weight="700" text-anchor="middle">LFP BATTERY STORAGE (BESS)</text>
  <text x="330" y="212" fill="#ffffff" font-size="14.5" font-weight="800" text-anchor="middle">{escape(bess_line)}</text>
  <text x="330" y="227" fill="#cbd5e1" font-size="9.5" text-anchor="middle">{escape(bess_sub)}</text>
  <rect x="495" y="170" width="166" height="64" rx="10" fill="#2c1d09" stroke="#f59e0b" stroke-width="2" />
  <text x="578" y="191" fill="#fcd34d" font-size="10.5" font-weight="700" text-anchor="middle">UTILITY GRID METER</text>
  <text x="578" y="212" fill="#ffffff" font-size="13.5" font-weight="700" text-anchor="middle">{escape(tariff_txt)}</text>
  <text x="578" y="227" fill="#cbd5e1" font-size="9.5" text-anchor="middle">LCOE: {escape(lcoe_txt)}</text>
  <text x="205" y="75" fill="#5eead4" font-size="10" font-weight="700" text-anchor="middle">DC BUS</text>
  <text x="455" y="75" fill="#93c5fd" font-size="10" font-weight="700" text-anchor="middle">AC BUS</text>
</svg>"""


def _svg_monthly_yield(monthly: list[dict[str, Any]]) -> str:
    if not monthly:
        return ""
    w, h, pad_l, pad_r, pad_t, pad_b = 560, 210, 48, 16, 22, 30
    max_kwh = max((m["kwh"] for m in monthly), default=1) or 1
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    bar_step = plot_w / len(monthly)
    bar_w = bar_step * 0.62
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg">', f'<rect width="{w}" height="{h}" rx="10" fill="#0b1120" />']
    for frac in (0.25, 0.5, 0.75, 1.0):
        y = pad_t + plot_h * (1.0 - frac)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1" />')
        parts.append(f'<text x="{pad_l - 6}" y="{y + 3:.1f}" fill="#94a3b8" font-size="9" text-anchor="end">{int(max_kwh * frac):,}</text>')
    for i, m in enumerate(monthly):
        bh = (m["kwh"] / max_kwh) * plot_h
        x = pad_l + i * bar_step + (bar_step - bar_w) / 2
        y = pad_t + plot_h - bh
        color = "#14b8a6" if m["kwh"] >= max_kwh * 0.75 else "#3b82f6"
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}" />')
        parts.append(f'<text x="{x + bar_w / 2:.1f}" y="{h - 10}" fill="#cbd5e1" font-size="9.5" text-anchor="middle">{escape(m["month"])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_cashflow(points: list[dict[str, Any]], currency: str, payback: float) -> str:
    if not points:
        return ""
    w, h, pad_l, pad_r, pad_t, pad_b = 560, 210, 64, 18, 22, 30
    vals = [p["net_cashflow"] for p in points]
    min_v = min(min(vals), 0.0)
    max_v = max(max(vals), 1.0)
    span = (max_v - min_v) or 1.0
    x_of = lambda yr: pad_l + (yr / 20.0) * (w - pad_l - pad_r)
    y_of = lambda v: h - pad_b - ((v - min_v) / span) * (h - pad_t - pad_b)
    y0 = y_of(0.0)
    path_d = " ".join(
        f"{'M' if i == 0 else 'L'} {x_of(p['year']):.1f} {y_of(p['net_cashflow']):.1f}"
        for i, p in enumerate(points)
    )
    area_d = f"{path_d} L {x_of(20):.1f} {y0:.1f} L {x_of(0):.1f} {y0:.1f} Z"
    pb_html = ""
    if payback and payback <= 20:
        pb_x = x_of(payback)
        bw, bh = 112, 20
        bx = max(pad_l + 6, min(w - pad_r - bw, pb_x - bw + 10))
        by = max(pad_t + 4, y0 - 30)
        pb_html = (
            f'<line x1="{pb_x:.1f}" y1="{y0:.1f}" x2="{pb_x:.1f}" y2="{h - pad_b}" stroke="#10b981" stroke-width="1.2" stroke-dasharray="3,3" />'
            f'<circle cx="{pb_x:.1f}" cy="{y0:.1f}" r="5" fill="#10b981" stroke="#fff" stroke-width="1.5" />'
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh}" rx="6" fill="#064e3b" stroke="#10b981" stroke-width="1" />'
            f'<text x="{bx + bw / 2:.1f}" y="{by + 13.5:.1f}" fill="#ecfdf5" font-size="10" font-weight="700" text-anchor="middle">Payback: {payback} yrs</text>'
        )
    grid = "".join(
        f'<line x1="{x_of(yr):.1f}" y1="{pad_t}" x2="{x_of(yr):.1f}" y2="{h - pad_b}" stroke="#1e293b" stroke-width="1" />'
        f'<text x="{x_of(yr):.1f}" y="{h - 10}" fill="#94a3b8" font-size="9.5" text-anchor="middle">Yr {yr}</text>'
        for yr in (0, 5, 10, 15, 20)
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="{w}" height="{h}" rx="10" fill="#0b1120" />{grid}'
        f'<line x1="{pad_l}" y1="{y0:.1f}" x2="{w - pad_r}" y2="{y0:.1f}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="4,4" />'
        f'<text x="{pad_l - 6}" y="{y0 + 3:.1f}" fill="#cbd5e1" font-size="9.5" text-anchor="end">0</text>'
        f'<text x="{pad_l - 6}" y="{pad_t + 8}" fill="#10b981" font-size="9.5" text-anchor="end">{escape(format_currency_short(max_v, currency))}</text>'
        f'<text x="{pad_l - 6}" y="{h - pad_b}" fill="#ef4444" font-size="9.5" text-anchor="end">{escape(format_currency_short(min_v, currency))}</text>'
        f'<path d="{area_d}" fill="rgba(20,184,166,0.16)" />'
        f'<path d="{path_d}" fill="none" stroke="#14b8a6" stroke-width="2.6" />'
        f"{pb_html}</svg>"
    )


def render_engineering_brief_html(call: dict[str, Any]) -> str:
    """Builds a standalone, mobile-responsive, print-ready HTML engineering dossier."""
    s = call.get("sizing")
    if not s:
        return f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8" /><meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SolarPulse AI — Brief Pending</title></head>
<body style="font-family:system-ui,sans-serif;background:#0b1120;color:#f8fafc;padding:32px;max-width:680px;margin:0 auto;">
<h2>SolarPulse AI — Engineering Brief ({escape(call['call_sid'])})</h2>
<p style="color:#94a3b8;">No sizing calculation has been completed for this call yet. Return to the live dashboard to run a sizing call.</p>
<p><a href="/" style="color:#14b8a6;">Back to Live Ops Dashboard</a></p></body></html>"""

    sz = s["sizing"]
    pr = s["production"]
    fn = s["financials"]
    rg = s["region"]
    irr = s.get("irradiance") or {}
    comp = s.get("engineering_compliance") or {}
    struct = comp.get("structural") or {}
    elec = comp.get("electrical") or {}
    warnings = s.get("engineering_warnings") or []
    bookings = call.get("bookings") or []
    handoffs = call.get("handoffs") or []

    src_badge = (
        f"Live Open-Meteo Satellite ({irr.get('data_year', 'Recent')})"
        if irr.get("source") == "live_open_meteo_satellite"
        else "Regional Solar Atlas Baseline"
    )
    coords = (
        f"{irr.get('latitude')}, {irr.get('longitude')} · Tilt {irr.get('optimal_tilt_deg')}° {irr.get('optimal_azimuth', '')}"
        if irr.get("latitude") is not None
        else rg["display_name"]
    )
    struct_color = "#10b981" if struct.get("status") == "PASS_STANDARD" else "#f59e0b"
    elec_color = "#10b981" if str(elec.get("status", "")).startswith("PASS") else "#f59e0b"

    warn_html = ""
    if warnings:
        items = "".join(f"<li>{escape(w)}</li>" for w in warnings)
        warn_html = f'<div class="warn"><strong>PE Engineering Advisories</strong><ul>{items}</ul></div>'

    booking_html = ""
    if bookings:
        b = bookings[0]
        booking_html = f"""<div class="card"><h3>Confirmed PE Site Survey</h3>
<p><strong>Ref:</strong> {escape(b['booking_id'])} · <strong>Engineer:</strong> {escape(b['engineer_name'])}</p>
<p><strong>Slot:</strong> {escape(b['slot_iso'].replace('T', ' '))} · <strong>Site:</strong> {escape(b['address'])}</p></div>"""

    handoff_html = ""
    if handoffs:
        h = handoffs[0]
        handoff_html = f"""<div class="card" style="border-color:#ef4444;"><h3>Priority PE Engineer Escalation</h3>
<p><strong>Ticket:</strong> {escape(h['ticket_id'])} · <strong>Urgency:</strong> {escape(h['urgency'].upper())}</p>
<p><strong>Reason:</strong> {escape(h['reason'])}</p></div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>SolarPulse AI — Engineering Brief {escape(call['call_sid'])}</title>
  <style>
    :root {{ --bg:#0b1120; --panel:#111827; --border:#334155; --text:#f8fafc; --muted:#94a3b8; --teal:#14b8a6; }}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; padding:18px; }}
    .wrap {{ max-width:960px; margin:0 auto; display:flex; flex-direction:column; gap:14px; }}
    .hdr {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }}
    .hdr h1 {{ font-size:20px; }}
    .hdr p {{ font-size:12.5px; color:var(--muted); }}
    .btn {{ background:var(--teal); color:#042f2e; border:none; border-radius:8px; padding:9px 14px; font-weight:700; font-size:13px; cursor:pointer; text-decoration:none; }}
    .btn-ghost {{ background:#1e293b; color:#e2e8f0; border:1px solid var(--border); }}
    .kpis {{ display:grid; grid-template-columns:repeat(3,1fr); gap:10px; }}
    @media (max-width:680px) {{ .kpis {{ grid-template-columns:repeat(2,1fr); }} }}
    .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px; }}
    .kpi .l {{ font-size:11px; color:var(--muted); text-transform:uppercase; }}
    .kpi .v {{ font-size:20px; font-weight:800; color:var(--teal); margin-top:3px; }}
    .kpi .s {{ font-size:11.5px; color:#cbd5e1; }}
    .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px 16px; display:flex; flex-direction:column; gap:10px; }}
    .card h3 {{ font-size:13.5px; text-transform:uppercase; letter-spacing:0.04em; color:#cbd5e1; }}
    .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
    @media (max-width:780px) {{ .grid2 {{ grid-template-columns:1fr; }} }}
    .pill {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:11px; font-weight:700; border:1px solid var(--border); background:#1e293b; }}
    .warn {{ background:#3b2506; border:1px solid #f59e0b; color:#fde68a; border-radius:10px; padding:12px 16px; font-size:13px; }}
    .warn ul {{ margin-left:18px; margin-top:6px; }}
    @media print {{
      body {{ background:#ffffff; color:#0f172a; padding:0; }}
      .no-print {{ display:none !important; }}
      .card, .kpi, .hdr {{ background:#ffffff; border-color:#cbd5e1; color:#0f172a; break-inside:avoid; }}
      .kpi .v {{ color:#0f766e; }}
      .kpi .s, .hdr p {{ color:#334155; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hdr">
      <div>
        <h1>SolarPulse AI — Preliminary Solar PV &amp; BESS Engineering Brief</h1>
        <p>Ref: <strong>{escape(call['call_sid'])}</strong> · Site: <strong>{escape(irr.get('resolved_name', rg['display_name']))}</strong> ({escape(coords)})</p>
        <p style="margin-top:4px;"><span class="pill">{escape(src_badge)}</span> <span class="pill">{rg['peak_sun_hours']} PSH/day</span> <span class="pill">{escape(s['inputs']['roof_type'].replace('_', ' ').title())}</span></p>
      </div>
      <div class="no-print" style="display:flex;gap:8px;">
        <button class="btn" onclick="window.print()">Print / Save PDF</button>
        <a class="btn btn-ghost" href="/">Live Ops Desk</a>
      </div>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="l">Solar PV Array</div><div class="v">{sz['pv_kwp']} kWp</div><div class="s">{sz['panel_count']} x {sz['panel_watts']}W TOPCon · {sz['required_roof_m2']} m2</div></div>
      <div class="kpi"><div class="l">LFP Battery (BESS)</div><div class="v" style="color:#a78bfa;">{sz['bess_kwh']:.0f} kWh</div><div class="s">{sz['backup_hours']:.0f}h critical backup ({sz['bess_modules']} modules)</div></div>
      <div class="kpi"><div class="l">Net CAPEX</div><div class="v" style="color:#3b82f6;">{escape(format_currency_short(fn['net_capex'], fn['currency']))}</div><div class="s">Gross {escape(format_currency_short(fn['gross_capex'], fn['currency']))}</div></div>
      <div class="kpi"><div class="l">Simple Payback</div><div class="v" style="color:#10b981;">{fn['payback_years']} yrs</div><div class="s">{escape(format_currency_short(fn['year1_savings'], fn['currency']))} / yr savings</div></div>
      <div class="kpi"><div class="l">Annual Solar Yield</div><div class="v" style="color:#f59e0b;">{int(pr['year1_generation_kwh']):,} kWh</div><div class="s">{pr['achieved_offset_pct']}% offset · {pr['co2_offset_tons_per_year']} t CO2/yr</div></div>
      <div class="kpi"><div class="l">20-Year Net Profit</div><div class="v" style="color:#38bdf8;">{escape(format_currency_short(fn['net_20yr_profit'], fn['currency']))}</div><div class="s">After O&amp;M &amp; Yr-12 BESS refresh</div></div>
    </div>

    {warn_html}

    <div class="grid2">
      <div class="card">
        <h3>Structural Roof Load Check ({escape(struct.get('standard', 'ASCE 7-22'))})</h3>
        <div><span class="pill" style="border-color:{struct_color};color:{struct_color};">{escape(struct.get('status', 'OK'))}</span>
             <span class="pill">{struct.get('added_dead_load_psf', 0)} psf ({struct.get('added_dead_load_kg_m2', 0)} kg/m2)</span>
             <span class="pill">Total: {struct.get('total_array_weight_kg', 0):,} kg</span></div>
        <p style="font-size:13px;color:#cbd5e1;">{escape(struct.get('summary', ''))}</p>
      </div>
      <div class="card">
        <h3>Electrical Panel Check ({escape(elec.get('standard', 'NEC 705.12'))})</h3>
        <div><span class="pill" style="border-color:{elec_color};color:{elec_color};">{escape(elec.get('status', 'OK'))}</span>
             <span class="pill">Main Panel: {elec.get('main_panel_amps', 200)}A</span>
             <span class="pill">Backfeed: {elec.get('required_breaker_amps', 0)}A</span></div>
        <p style="font-size:13px;color:#cbd5e1;">{escape(elec.get('summary', ''))}</p>
      </div>
    </div>

    <div class="card">
      <h3>Single-Line Electrical Schematic</h3>
      {_svg_single_line(s)}
    </div>

    <div class="grid2">
      <div class="card">
        <h3>12-Month Seasonal Solar Yield (kWh/mo)</h3>
        {_svg_monthly_yield(pr.get('monthly_generation_12') or [])}
      </div>
      <div class="card">
        <h3>20-Year Cumulative Net Cashflow</h3>
        {_svg_cashflow(fn['cashflow_20yr'], fn['currency'], fn['payback_years'])}
      </div>
    </div>

    {booking_html}
    {handoff_html}

    <p style="text-align:center;font-size:11.5px;color:#64748b;padding:8px 0;">
      Generated live by SolarPulse AI (Twilio ConversationRelay + Deterministic PE Pre-Engineering Engine) · Preliminary estimate subject to on-site PE structural &amp; electrical inspection.
    </p>
  </div>
</body>
</html>"""
