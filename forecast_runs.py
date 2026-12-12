"""Recursive forecasts and durable, individually selectable forecast runs."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
import pandas as pd

from ai_methods_v2.registry import METHOD_REGISTRY

MONTH_KEYS = ["Province", "Forecast_Month"]
PREDICTION_KEYS = ["Method_ID", *MONTH_KEYS]
RUN_COLUMNS = [
    "Run_ID", "Run_At", "Method_ID", "Method_Name", *MONTH_KEYS,
    "Train_Cutoff", "Horizon_Months", "Predicted_Load_kWh",
    "Temperature_C", "Temperature_Source",
]


def forecast_cutoff(artifacts, methods, provinces):
    selected = [artifacts.get(method, {}).get(p) for method in methods for p in provinces]
    if not selected or any(artifact is None for artifact in selected):
        raise ValueError("กรุณาฝึกโมเดลให้ครบทุกวิธีและจังหวัดที่เลือก")
    cutoffs = {pd.Timestamp(artifact["train_cutoff"]) for artifact in selected}
    if len(cutoffs) != 1:
        raise ValueError("โมเดลที่เลือกต้องฝึกถึงเดือนเดียวกัน")
    return cutoffs.pop()


def historical_temperature(actual, province, target):
    history = actual.loc[actual["Province"].eq(province)].sort_values("Date")
    same_month = history.loc[history["Date"].dt.month.eq(target.month), "Temperature_C"]
    if not same_month.empty:
        return float(same_month.median()), "Estimated: historical same-month median through cutoff"
    return float(history["Temperature_C"].iloc[-1]), "Estimated: latest temperature through cutoff"


def forecast_range(data, artifacts, methods, provinces, end_month, temperatures):
    cutoff = forecast_cutoff(artifacts, methods, provinces)
    actual = data.loc[data["Date"].le(cutoff) & data["Province"].isin(provinces)].copy()
    if actual.duplicated(["Province", "Date"]).any():
        raise ValueError("ข้อมูลจริงซ้ำในจังหวัดและเดือนเดียวกัน")
    if not actual.groupby("Province")["Date"].max().reindex(provinces).eq(cutoff).all():
        raise ValueError("ข้อมูลจริงต้องมีครบทุกจังหวัด ณ เดือนสิ้นสุดการฝึก")
    months = pd.period_range(cutoff.to_period("M") + 1, end_month, freq="M")
    if months.empty:
        raise ValueError("เดือนปลายทางต้องอยู่หลังเดือนสิ้นสุดการฝึก")

    rows = []
    run_id = uuid4().hex
    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for method in methods:
        forecaster = METHOD_REGISTRY[method]()
        for province in provinces:
            history = actual.loc[actual["Province"].eq(province)].copy()
            artifact = artifacts[method][province]
            for horizon, month in enumerate(months, start=1):
                target = month.to_timestamp()
                origin = (month - 1).to_timestamp()
                temperature, source = temperatures[province, str(month)]
                if not np.isfinite(temperature) or not str(source).strip():
                    raise ValueError(f"ข้อมูลอุณหภูมิไม่ครบ: {province} / {month}")
                prediction = forecaster.predict(
                    artifact, history, next_temperature=temperature, forecast_origin=origin,
                ).iloc[0].to_dict()
                load = prediction["Predicted_Load_kWh"]
                if not np.isfinite(load) or pd.Period(prediction["Forecast_Month"], "M") != month:
                    raise ValueError(f"ผลพยากรณ์ไม่ถูกต้อง: {method} / {province} / {month}")
                if horizon > 1:
                    prediction.pop("PI_Lower", None)
                    prediction.pop("PI_Upper", None)
                rows.append({
                    **prediction, "Forecast_Month": str(month), "Horizon_Months": horizon,
                    "Temperature_Source": source, "Run_ID": run_id, "Run_At": run_at,
                })
                # This history belongs to a single method and province.
                history = pd.concat([history, pd.DataFrame([{
                    "Province": province, "Date": target, "Load_(kWh)": load,
                    "Temperature_C": temperature, "Month_Num": target.month, "Year": target.year,
                }])], ignore_index=True)
    return pd.DataFrame(rows)


def forecast_year(data, year, provinces, progress=None):
    """Run rolling one-step fits, followed by one independent recursive tail."""
    if len(set(provinces)) != 19:
        raise ValueError("โหมดทั้งปีต้องใช้ 19 จังหวัด")
    methods = list(METHOD_REGISTRY)
    months = pd.period_range(f"{year}-01", f"{year}-12", freq="M")
    limit = pd.Period("2026-09", freq="M") if year == 2026 else months[-1]
    actual = data.loc[data["Province"].isin(provinces) & data["Date"].le(limit.to_timestamp())]
    if actual.duplicated(["Province", "Date"]).any():
        raise ValueError("ข้อมูลจริงซ้ำในจังหวัดและเดือนเดียวกัน")
    counts = actual.groupby("Date")["Province"].nunique()
    complete = counts.index[counts.eq(len(provinces))]
    if complete.empty:
        raise ValueError("ไม่พบเดือนที่มีข้อมูลจริงครบ 19 จังหวัด")
    last_actual = complete.max().to_period("M")
    actual = actual.loc[actual["Date"].isin(complete)]

    # CARR-1M requires at least 48 months. Only start fits with enough
    # observations for every province, so a month is never exported partially.
    minimum_history = actual.groupby("Province")["Date"].apply(
        lambda dates: dates.sort_values().iloc[47] if len(dates) >= 48 else pd.NaT
    ).reindex(provinces)
    if minimum_history.isna().any():
        raise ValueError("ต้องมีข้อมูลย้อนหลังอย่างน้อย 48 เดือนสำหรับทุกจังหวัด")
    eligible = set(complete[complete >= minimum_history.max()].to_period("M"))
    # Group targets that share an origin. A missing month uses the previous
    # complete origin until a newer complete observation becomes available.
    jobs = {}
    origins = iter(sorted(eligible))
    next_origin = next(origins, None)
    origin = None
    for month in months:
        while next_origin is not None and next_origin < month:
            origin = next_origin
            next_origin = next(origins, None)
        if origin is not None:
            jobs[origin] = month

    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for step, (origin, end) in enumerate(jobs.items(), start=1):
            cutoff = origin.to_timestamp()
            history = actual.loc[actual["Date"].le(cutoff)]
            by_province = {p: frame.copy() for p, frame in history.groupby("Province")}

            def fit(task):
                method, province = task
                return method, province, METHOD_REGISTRY[method]().train(
                    by_province[province], train_cutoff=cutoff, include_validation=False,
                )

            artifacts = {method: {} for method in methods}
            for method, province, model in pool.map(
                fit, [(method, province) for method in methods for province in provinces]
            ):
                artifacts[method][province] = model

            temperatures = {
                (province, str(month)): historical_temperature(
                    by_province[province], province, month.to_timestamp()
                )
                for month in pd.period_range(origin + 1, end, freq="M")
                for province in provinces
            }
            batch = forecast_range(history, artifacts, methods, provinces, end, temperatures)
            walk_forward = batch["Horizon_Months"].eq(1) & batch["Forecast_Month"].le(str(last_actual))
            rows.append(batch.assign(Forecast_Type=np.where(
                walk_forward, "Walk-forward", "Recursive",
            )).loc[batch["Forecast_Month"].ge(str(months[0]))])
            if progress is not None:
                progress(step, len(jobs), str(end))

    if not rows:
        raise ValueError("ปีที่เลือกไม่มีเดือนที่สร้างผลพยากรณ์ได้จากข้อมูลที่มี")
    result = pd.concat(rows, ignore_index=True)
    observed_months = result["Forecast_Month"].nunique()
    if (result.duplicated(PREDICTION_KEYS).any()
            or len(result) != observed_months * len(methods) * len(provinces)):
        raise ValueError("รายการพยากรณ์ไม่ครบในเดือนที่สร้างหรือมีรายการซ้ำ")
    return result.assign(
        Run_ID=uuid4().hex,
        Run_At=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    ).sort_values(["Forecast_Month", "Province", "Method_ID"]).reset_index(drop=True)


def read_run(file):
    frame = pd.read_csv(file, dtype={"Run_ID": str, "Forecast_Month": str}, float_precision="round_trip")
    if frame.empty or not set(RUN_COLUMNS).issubset(frame):
        raise ValueError("ไฟล์ต้องเป็น CSV ผลพยากรณ์ที่ส่งออกจากแอป")
    if (frame[RUN_COLUMNS].isna().any().any()
            or frame["Run_ID"].nunique() != 1
            or frame.duplicated(PREDICTION_KEYS).any()
            or not frame["Forecast_Month"].str.fullmatch(r"\d{4}-(0[1-9]|1[0-2])").all()
            or not frame["Method_ID"].isin(METHOD_REGISTRY).all()):
        raise ValueError("ข้อมูลรอบพยากรณ์ไม่ถูกต้องหรือมีรายการซ้ำ")
    for column in ("Predicted_Load_kWh", "Temperature_C", "Horizon_Months"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(frame[column]).all():
            raise ValueError(f"ข้อมูล {column} ไม่ถูกต้อง")
    return frame


def save_run(directory, frame):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    first, last = frame["Forecast_Month"].min(), frame["Forecast_Month"].max()
    timestamp = pd.Timestamp(frame["Run_At"].iat[0]).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"forecast-{first}_to_{last}_{timestamp}_{frame['Run_ID'].iat[0]}.csv"
    temp = None
    try:
        with NamedTemporaryFile(dir=directory, delete=False) as pending:
            temp = Path(pending.name)
            pending.write(frame.to_csv(index=False).encode("utf-8-sig"))
        # A finished file becomes visible in one operation, without replacing another run.
        path.hardlink_to(temp)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return path


def annual_series(actual, predictions, province, year, *, aggregate_provinces=None):
    """Return monthly values for one province, or complete study-area totals."""
    months = pd.period_range(f"{year}-01", f"{year}-12", freq="M").astype(str)
    chart = pd.DataFrame(index=pd.Index(months, name="Month"))

    def monthly_values(rows, month_col, value_col):
        if aggregate_provinces is None:
            selected = rows.loc[rows["Province"].eq(province)]
            return selected.drop_duplicates(month_col, keep="last").set_index(month_col)[value_col]

        selected = rows.loc[rows["Province"].isin(aggregate_provinces)]
        values = selected.drop_duplicates(["Province", month_col], keep="last").copy()
        values[value_col] = values[value_col].where(np.isfinite(values[value_col]))
        return values.groupby(month_col)[value_col].sum(min_count=len(aggregate_provinces))

    if actual is not None:
        rows = actual.assign(Month=actual["Date"].dt.strftime("%Y-%m"))
        chart["Actual"] = monthly_values(rows, "Month", "Load_(kWh)")
    else:
        chart["Actual"] = np.nan
    for method, cls in METHOD_REGISTRY.items():
        if predictions.empty:
            chart[cls.method_name] = np.nan
            continue
        rows = predictions.loc[predictions["Method_ID"].eq(method)]
        chart[cls.method_name] = monthly_values(rows, "Forecast_Month", "Predicted_Load_kWh")
    return chart
