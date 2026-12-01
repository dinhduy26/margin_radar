from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd


def _pct(x, nd=1):
    if x is None or pd.isna(x):
        return "-"
    return ("{:,.%df}" % nd).format(100 * float(x)).replace(",", "§").replace(".", ",").replace("§", ".") + "%"


def _num(x, nd=2):
    if x is None or pd.isna(x):
        return "-"
    return ("{:,.%df}" % nd).format(float(x)).replace(",", "§").replace(".", ",").replace("§", ".")


def market_view(risk_ratio: Optional[float], thermo_cat: Optional[str], weak: List[str], strong: List[str]) -> Dict:
    lines = []
    has_ratio = risk_ratio is not None and not pd.isna(risk_ratio)
    if has_ratio:
        if risk_ratio >= 1.5:
            lines.append("Xác suất giảm mạnh trung bình toàn thị trường bằng %s lần mức bình thường: rủi ro hệ thống ở mức cao." % _num(risk_ratio))
        elif risk_ratio >= 1.0:
            lines.append("Xác suất giảm mạnh trung bình bằng %s lần mức bình thường: rủi ro nhỉnh hơn bình thường." % _num(risk_ratio))
        else:
            lines.append("Xác suất giảm mạnh trung bình bằng %s lần mức bình thường: rủi ro cấp mã thấp hơn bình thường." % _num(risk_ratio))
    if thermo_cat:
        lines.append("Nhiệt kế thị trường đang ở mức **%s**." % thermo_cat)
    if not has_ratio and not thermo_cat:
        tone = "Chưa đủ dữ liệu"
    elif (has_ratio and risk_ratio >= 1.5) or thermo_cat == "Tiêu cực":
        tone = "Rủi ro cao"
    elif (has_ratio and risk_ratio >= 1.0) or thermo_cat == "Thận trọng":
        tone = "Cần thận trọng"
    else:
        tone = "Bình thường"
    if has_ratio and thermo_cat and (risk_ratio < 1.0) == (thermo_cat in ("Tiêu cực", "Thận trọng")):
        lines.append("Hai thước đo chưa cùng chiều: %s, trong khi nhiệt kế (tổng hợp xu hướng, độ rộng, dòng tiền) ở mức %s."
                     % ("rủi ro cấp mã thấp" if risk_ratio < 1.0 else "rủi ro cấp mã cao", thermo_cat))
    if weak:
        lines.append("Tín hiệu yếu nhất so với lịch sử 1 năm: %s." % ", ".join(weak))
    if strong:
        lines.append("Tín hiệu tốt nhất: %s." % ", ".join(strong))
    return {"title": "Bức tranh thị trường", "tone": tone, "lines": lines}


def risk_group(n_total: int, n_alert: int, n_watch: int, top: List[str], top_sector: Optional[str],
               filters: str, thr: Optional[float]) -> Dict:
    lines = ["Trong %d mã thỏa bộ lọc (%s): %d mã ở mức Cảnh báo, %d mã ở mức Theo dõi." % (n_total, filters, n_alert, n_watch)]
    if thr is not None and not pd.isna(thr):
        lines.append("Ngưỡng Cảnh báo hiện tại là xác suất %s, được chọn trên dữ liệu kiểm định chứ không đặt tùy ý." % _pct(thr, 2))
    if top:
        lines.append("Các mã có xác suất cao nhất: %s." % ", ".join(top))
    if top_sector:
        lines.append("Ngành có xác suất trung bình cao nhất: %s." % top_sector)
    tone = "Tập trung" if n_total and n_alert / n_total >= 0.1 else "Phân tán" if n_alert else "Không có mã Cảnh báo"
    return {"title": "Nhóm cổ phiếu rủi ro", "tone": tone, "lines": lines}


def symbol_view(sym: Optional[str], prob: Optional[float], level: Optional[str], base: Optional[float],
                up: List[str], down: List[str], events: List[str]) -> Dict:
    if not sym:
        return {"title": "Mã đang xem", "tone": "Chưa chọn", "lines": ["Chọn một mã ở trang Chi tiết mã để xem nhận định riêng."]}
    lines = ["%s: xác suất %s (%s lần tỷ lệ nền), mức %s." % (sym, _pct(prob, 2), _num(prob / base if base else None, 1), level)]
    if up:
        lines.append("Yếu tố đẩy rủi ro lên: %s." % ", ".join(up))
    if down:
        lines.append("Yếu tố kéo rủi ro xuống: %s." % ", ".join(down))
    for e in events:
        lines.append("Sự kiện quyền sắp tới: %s." % e)
    return {"title": "Mã đang xem", "tone": level or "-", "lines": lines}


def portfolio_view(rep: Optional[Dict], alerts: List[str], events: List[str], worst_stress: Optional[Dict]) -> Dict:
    if not rep:
        return {"title": "Danh mục ký quỹ", "tone": "Chưa nhập", "lines": ["Nhập danh mục ở trang Danh mục margin để có nhận định riêng."]}
    lines = ["Tỷ lệ ký quỹ hiện tại %s; danh mục chịu được mức giảm đều %s trước khi bị gọi ký quỹ và %s trước khi bị bán giải chấp."
             % (_pct(rep["ratio"]), _pct(rep["drop_to_call"]), _pct(rep["drop_to_force"])),
             "Xác suất bị gọi ký quỹ theo mô phỏng lịch sử có lọc: %s trong 1 phiên, %s trong 5 phiên."
             % (_pct(rep.get("p_call_1"), 2), _pct(rep.get("p_call_5"), 2))]
    if alerts:
        lines.append("Mã trong danh mục đang ở mức Cảnh báo: %s." % ", ".join(alerts))
    for e in events:
        lines.append("Sự kiện quyền: %s." % e)
    if worst_stress:
        if worst_stress.get("force_date"):
            lines.append("Nếu lặp lại đợt %s, danh mục bị gọi ký quỹ sau %d phiên và bị bán giải chấp sau %d phiên."
                         % (worst_stress["name"], worst_stress["call_session"], worst_stress["force_session"]))
        elif worst_stress.get("call_date"):
            lines.append("Nếu lặp lại đợt %s, danh mục bị gọi ký quỹ sau %d phiên." % (worst_stress["name"], worst_stress["call_session"]))
        else:
            lines.append("Danh mục vượt qua đợt %s mà không chạm ngưỡng gọi ký quỹ (tỷ lệ thấp nhất %s)."
                         % (worst_stress["name"], _pct(worst_stress["min_ratio"])))
    p5 = rep.get("p_call_5") or 0
    hit = bool(worst_stress and worst_stress.get("call_date"))
    tone = "Mong manh" if rep["ratio"] < rep["m_call"] or p5 >= 0.10 else "Cần theo dõi" if p5 >= 0.02 or alerts or hit else "Có vùng đệm"
    return {"title": "Danh mục ký quỹ", "tone": tone, "lines": lines}


def scenarios(thermo_val: List[Dict], thermo_cat: Optional[str], rep: Optional[Dict]) -> List[Dict]:
    v = {r["category"]: r for r in (thermo_val or []) if r.get("days")}
    base = v.get(thermo_cat or "", {})
    worst = max(v.values(), key=lambda r: r.get("p_drop3") or 0) if v else {}
    best = min(v.values(), key=lambda r: r.get("p_drop3") or 1) if v else {}
    out = []

    def row(name, r, cond):
        if not r:
            return {"name": name, "condition": cond, "lines": ["Chưa đủ lịch sử để lượng hóa."]}
        return {"name": name, "condition": cond, "lines": [
            "Trong lịch sử từ 2018, ở mức nhiệt kế %s (%d phiên), VN-Index 5 phiên sau thay đổi trung bình %s; "
            "xác suất giảm từ 3%% trở lên là %s." % (r["category"], r["days"], _pct(r["mean_fwd"], 2), _pct(r["p_drop3"]))]}
    out.append(row("Thuận lợi", best, "Các tín hiệu cải thiện về nhóm có lịch sử ít giảm mạnh nhất"))
    out.append(row("Cơ sở", base, "Các tín hiệu giữ nguyên như hiện tại"))
    out.append(row("Bất lợi", worst, "Các tín hiệu xấu đi về nhóm có lịch sử giảm mạnh nhiều nhất"))
    if rep and rep.get("var95_5") is not None:
        out[2]["lines"].append("Với danh mục đã nhập, mức lỗ 5 phiên chỉ bị vượt qua với xác suất 5%% là %s giá trị chứng khoán."
                               % _pct(rep["var95_5"]))
    return out


def what_changes(signals: pd.Series) -> List[str]:
    out = []
    if signals is None or signals.empty:
        return out
    lab = {"breadth5": "độ rộng thị trường", "frgn5": "khối ngoại", "trend50": "xu hướng VN-Index", "floor5": "số mã giảm sàn",
           "model_risk": "xác suất giảm mạnh của mô hình", "basis": "chênh lệch phái sinh", "prop5": "tự doanh",
           "vol": "biến động", "liq": "thanh khoản", "mom20": "động lượng ngắn hạn"}
    sig = signals.dropna().astype(float)
    sig = sig[sig.index.isin(list(lab))].sort_values()
    for k, s in sig[sig < 0.2].head(3).items():
        out.append("Nếu %s cải thiện lên trên phân vị 20%% lịch sử 1 năm (hiện %s), nhận định sẽ bớt tiêu cực." % (lab[k], _num(s)))
    for k, s in sig[sig > 0.8].sort_values(ascending=False).head(2).items():
        out.append("Nếu %s giảm xuống dưới phân vị 80%% (hiện %s), phần hỗ trợ từ tín hiệu này sẽ mất." % (lab[k], _num(s)))
    return out


def reliability(pooled: Optional[Dict], years_better: Optional[str], fwd: Optional[Dict], target_label: str, model_label: str,
                backtest: Optional[Dict]) -> Dict:
    lines = []
    if pooled:
        lines.append("Với mục tiêu %s, mô hình %s đạt AUC ngoài mẫu %s, PR-AUC %s (tỷ lệ nền %s), hơn mô hình chuẩn %s năm."
                     % (target_label.lower(), model_label, _num(pooled.get("auc"), 3), _num(pooled.get("ap"), 3),
                        _pct(pooled.get("base_rate"), 1), years_better or "-"))
        lines.append("Độ chính xác của mức Cảnh báo là %s: phần lớn mã bị cảnh báo vẫn không giảm mạnh." % _pct(pooled.get("precision")))
    if backtest and backtest.get("ok"):
        lv = {bool(r["alert"]): r for r in backtest.get("by_level", [])}
        if True in lv and "mean_gap" in lv[True]:
            lines.append("Ở các mã Cảnh báo, phần lớn mức giảm diễn ra ngay khi mở cửa phiên sau (chênh lệch qua đêm trung bình %s, "
                         "trong phiên %s), nên hành động sau khi có cảnh báo chỉ tránh được phần trong phiên."
                         % (_pct(lv[True]["mean_gap"], 2), _pct(lv[True]["mean_intra"], 2)))
        lines.append("Kiểm tra giá trị kinh tế %s - %s (bán ở phiên mở cửa kế tiếp, đã trừ phí): sụt giảm lớn nhất của danh mục vay 2 lần "
                     "là %s khi hạ đòn bẩy theo cảnh báo, %s khi giữ nguyên và %s khi loại ngẫu nhiên cùng số mã."
                     % (backtest["from"][:4], backtest["to"][:4], _pct(backtest["deleverage"]["max_drawdown"]),
                        _pct(backtest["hold"]["max_drawdown"]), _pct(backtest["placebo"]["max_drawdown"])))
    if fwd and fwd.get("days"):
        lines.append("Kiểm định tiến tới: %d ngày dự báo đã có kết quả, %d sự kiện; số ngày còn ít nên chỉ mang tính tham khảo."
                     % (fwd["days"], fwd.get("events", 0)))
    tone = "Khá" if pooled and (pooled.get("auc") or 0) >= 0.8 else "Trung bình" if pooled and (pooled.get("auc") or 0) >= 0.7 else "Hạn chế"
    return {"title": "Độ tin cậy của nhận định", "tone": tone, "lines": lines}
