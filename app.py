import io
import os
import re
import zipfile
from collections import defaultdict
from typing import Iterable, List, Tuple

import pandas as pd
import streamlit as st


REQUIRED_COLUMNS = [
    "交易时间",
    "借贷类型",
    "交易金额（分）",
    "对手方接收金额（分）",
    "对手侧账户名称",
    "对手方ID",
]

LEGACY_ALIASES = {
    "借贷关系": "借贷类型",
    "对方接收金额（分）": "对手方接收金额（分）",
    "对方接收金额": "对手方接收金额（分）",
    "对手方接收金额（分）": "对手方接收金额（分）",
}


def normalize_name(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    text = text.replace("\u3000", " ")
    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("：", ":").replace("，", ",")
    return re.sub(r"\s+", "", text)


def normalize_header(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    text = text.replace("\u3000", " ")
    text = text.replace("\ufeff", "")
    text = text.replace("（", "(").replace("）", ")")
    text = text.replace("：", ":").replace("，", ",")
    text = re.sub(r"\s+", "", text)
    return text.lower()


def coerce_numeric(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip()
    if text in {"", "nan", "None", "null", "NULL"}:
        return float("nan")
    text = text.replace(",", "").replace("￥", "").replace("¥", "")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def detect_delimiter(sample: str) -> str:
    candidates = [",", ";", "\t", "|", " "]
    counts = {delim: sample.count(delim) for delim in candidates}
    return max(candidates, key=lambda d: counts[d])


def read_txt_content(raw_bytes: bytes, source_name: str):
    encodings = ["utf-8-sig", "gbk", "gb18030", "utf-16", "latin1"]
    decoded = None
    for encoding in encodings:
        try:
            decoded = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        decoded = raw_bytes.decode("utf-8", errors="replace")

    sample = decoded[:2000]
    delimiter = detect_delimiter(sample)
    if delimiter == " ":
        delimiter = None

    try:
        import csv
        from io import StringIO

        rows = list(csv.reader(StringIO(decoded), delimiter=delimiter if delimiter else None))
    except Exception:
        return pd.DataFrame()

    if not rows:
        return pd.DataFrame()

    header = rows[0]
    data_rows = []
    for line_no, row in enumerate(rows[1:], start=2):
        if not row or all((cell is None or str(cell).strip() == "") for cell in row):
            continue
        row = list(row)
        while len(row) < len(header):
            row.append("")
        if len(row) > len(header):
            row = row[: len(header)]
        record = {header[idx]: row[idx] for idx in range(len(header))}
        record["__source_file__"] = source_name
        record["__line_no__"] = line_no
        data_rows.append(record)

    if not data_rows:
        return pd.DataFrame()

    return pd.DataFrame(data_rows)


def parse_uploaded_files(uploaded_files: Iterable) -> Tuple[pd.DataFrame, int]:
    frames = []
    total_rows = 0

    for uploaded in uploaded_files:
        name = uploaded.name
        raw = uploaded.read()

        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                names = sorted(zf.namelist())
                for member in names:
                    if member.endswith("/"):
                        continue
                    if not member.lower().endswith(".txt"):
                        continue
                    data = zf.read(member)
                    df = read_txt_content(data, os.path.basename(member))
                    if not df.empty:
                        frames.append(df)
                        total_rows += len(df)
        else:
            if not name.lower().endswith(".txt"):
                continue
            df = read_txt_content(raw, name)
            if not df.empty:
                frames.append(df)
                total_rows += len(df)

    if not frames:
        return pd.DataFrame(), 0

    return pd.concat(frames, ignore_index=True), total_rows


def resolve_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    mapping = {}
    normalized_to_original = {normalize_header(col): col for col in df.columns}

    for required in REQUIRED_COLUMNS:
        target_key = normalize_header(required)
        if target_key in normalized_to_original:
            mapping[normalized_to_original[target_key]] = required
            continue

        for old_name, real_name in LEGACY_ALIASES.items():
            if required == real_name and normalize_header(old_name) in normalized_to_original:
                mapping[normalized_to_original[normalize_header(old_name)]] = required
                break

    if not mapping:
        return df

    return df.rename(columns=mapping)


def build_clean_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df.empty:
        return raw_df

    df = resolve_required_columns(raw_df.copy())
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"缺少必要字段：{', '.join(missing)}")

    df["__source_file__"] = df.get("__source_file__", "unknown.txt")
    df["__line_no__"] = pd.to_numeric(df.get("__line_no__", 0), errors="coerce").fillna(0).astype(int)

    df["交易时间"] = pd.to_datetime(df["交易时间"], errors="coerce")
    df["借贷类型"] = df["借贷类型"].astype(str).str.strip()
    df["交易金额（分）"] = df["交易金额（分）"].map(coerce_numeric)
    df["对手方接收金额（分）"] = df["对手方接收金额（分）"].map(coerce_numeric)
    df["对手侧账户名称"] = df["对手侧账户名称"].fillna("").astype(str).str.strip()
    df["对手方ID"] = df["对手方ID"].fillna("").astype(str).str.strip()

    df = df.dropna(subset=["交易时间"]).copy()
    df = df.sort_values("交易时间", ascending=True).reset_index(drop=True)
    return df


def is_packet_start(row: pd.Series) -> bool:
    try:
        rel = str(row.get("借贷类型", "")).strip()
        amount = float(row.get("交易金额（分）", 0) or 0)
        receive = float(row.get("对手方接收金额（分）", 0) or 0)
        return rel == "出" and receive < amount
    except Exception:
        return False


def build_member_summary(packet_rows: List[pd.Series]) -> List[dict]:
    details = []
    for row in packet_rows:
        details.append(
            {
                "对手侧账户名称": str(row.get("对手侧账户名称", "")),
                "对手方ID": str(row.get("对手方ID", "")),
                "领取金额": float(row.get("对手方接收金额（分）", 0) or 0),
                "来源文件": str(row.get("__source_file__", "")),
                "原始行号": int(row.get("__line_no__", 0) or 0),
            }
        )
    return details


def analyze_packets(df: pd.DataFrame):
    formal_packets = []
    abnormal_packets = []
    member_counts = defaultdict(int)

    i = 0
    while i < len(df):
        row = df.iloc[i]
        if not is_packet_start(row):
            i += 1
            continue

        packet_amount = float(row.get("交易金额（分）", 0) or 0)
        packet_time = row["交易时间"]
        packet_rows = []
        cumulative = 0.0
        j = i + 1
        matched = False

        while j < len(df):
            current = df.iloc[j]
            amount = float(current.get("对手方接收金额（分）", 0) or 0)
            packet_rows.append(current)
            cumulative += amount

            if cumulative > packet_amount:
                abnormal_packets.append(
                    {
                        "红包编号": len(formal_packets) + 1,
                        "发出时间": packet_time,
                        "红包金额": packet_amount,
                        "累计金额": cumulative,
                        "状态": "匹配异常",
                        "异常位置": current.get("__source_file__", ""),
                        "异常行号": int(current.get("__line_no__", 0) or 0),
                        "成员明细": build_member_summary(packet_rows),
                    }
                )
                i = j + 1
                matched = True
                break

            if cumulative == packet_amount:
                matched = True
                details = build_member_summary(packet_rows)
                formal_packets.append(
                    {
                        "红包编号": len(formal_packets) + 1,
                        "发出时间": packet_time,
                        "红包金额": packet_amount,
                        "成员数量": len(details),
                        "成员明细": details,
                    }
                )
                for item in details:
                    key = (item["对手侧账户名称"], item["对手方ID"])
                    member_counts[key] += 1
                i = j + 1
                break

            j += 1

        if not matched:
            abnormal_packets.append(
                {
                    "红包编号": len(formal_packets) + 1,
                    "发出时间": packet_time,
                    "红包金额": packet_amount,
                    "累计金额": cumulative,
                    "状态": "疑似红包-未完成匹配",
                    "异常位置": "数据结束",
                    "异常行号": 0,
                    "成员明细": build_member_summary(packet_rows),
                }
            )
            i = len(df)

    member_rows = []
    for (name, uid), count in member_counts.items():
        member_rows.append({"对手侧账户名称": name, "对手方ID": uid, "出现红包数": count})

    if member_rows:
        member_df = pd.DataFrame(member_rows)
        member_df = member_df.sort_values(["出现红包数", "对手侧账户名称", "对手方ID"], ascending=[False, True, True]).reset_index(drop=True)
    else:
        member_df = pd.DataFrame(columns=["对手侧账户名称", "对手方ID", "出现红包数"])

    packet_df = pd.DataFrame(
        [
            {
                "红包编号": packet["红包编号"],
                "发出时间": packet["发出时间"],
                "红包金额": packet["红包金额"],
                "成员数量": packet["成员数量"],
            }
            for packet in formal_packets
        ],
        columns=["红包编号", "发出时间", "红包金额", "成员数量"],
    )
    abnormal_df = pd.DataFrame(
        [
            {
                "红包编号": item["红包编号"],
                "发出时间": item["发出时间"],
                "红包金额": item["红包金额"],
                "累计金额": item["累计金额"],
                "状态": item["状态"],
                "异常位置": item["异常位置"],
                "异常行号": item["异常行号"],
            }
            for item in abnormal_packets
        ],
        columns=["红包编号", "发出时间", "红包金额", "累计金额", "状态", "异常位置", "异常行号"],
    )
    return formal_packets, member_df, packet_df, abnormal_df


def to_excel_bytes(member_df: pd.DataFrame, packet_df: pd.DataFrame, abnormal_df: pd.DataFrame):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        if not member_df.empty:
            member_df.to_excel(writer, index=False, sheet_name="群成员名单")
        if not packet_df.empty:
            packet_df.to_excel(writer, index=False, sheet_name="红包明细")
        if not abnormal_df.empty:
            abnormal_df.to_excel(writer, index=False, sheet_name="异常红包")
    output.seek(0)
    return output.getvalue()


def main():
    st.set_page_config(page_title="群红包识别", layout="wide")
    st.title("群红包及群成员识别程序")

    uploaded_files = st.file_uploader(
        "上传 TXT 文件或 ZIP 文件夹",
        type=["txt", "zip"],
        accept_multiple_files=True,
        help="可上传多个 TXT 文件，也可上传包含 TXT 的 ZIP 压缩包。",
    )

    if uploaded_files:
        raw_df, total_rows = parse_uploaded_files(uploaded_files)
        file_count = len(uploaded_files)
        st.write(f"文件数量：{file_count}")
        st.write(f"流水数量：{total_rows}")

        if raw_df.empty:
            st.warning("未读取到有效数据，请确认文件内容包含字段名以及正确的分隔符。")
            return

        try:
            clean_df = build_clean_dataframe(raw_df)
        except ValueError as exc:
            st.error(str(exc))
            return

        if st.button("开始识别群红包", use_container_width=True):
            formal_packets, member_df, packet_df, abnormal_df = analyze_packets(clean_df)

            summary_count = len(formal_packets)
            involved_count = len(member_df)
            abnormal_count = len(abnormal_df)

            col1, col2, col3 = st.columns(3)
            col1.metric("识别红包", f"{summary_count} 个")
            col2.metric("涉及成员", f"{involved_count} 人")
            col3.metric("异常红包", f"{abnormal_count} 个")

            st.subheader("群成员名单")
            if member_df.empty:
                st.info("未识别到成员。")
            else:
                st.dataframe(member_df, use_container_width=True, hide_index=True)

            st.subheader("红包明细")
            if packet_df.empty:
                st.info("未识别到正式红包。")
            else:
                st.dataframe(packet_df, use_container_width=True, hide_index=True)
                for packet in formal_packets:
                    with st.expander(f"红包#{packet['红包编号']} | {packet['发出时间']} | 金额：{packet['红包金额']} 分"):
                        detail_df = pd.DataFrame(packet["成员明细"])
                        st.dataframe(detail_df, use_container_width=True, hide_index=True)

            st.subheader("异常红包")
            if abnormal_df.empty:
                st.info("暂无异常红包。")
            else:
                st.dataframe(abnormal_df, use_container_width=True, hide_index=True)

            excel_bytes = to_excel_bytes(member_df, packet_df, abnormal_df)
            st.download_button(
                "导出Excel",
                data=excel_bytes,
                file_name="群红包识别结果.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
    else:
        st.info("请上传 TXT 文件或 ZIP 压缩包后开始分析。")


if __name__ == "__main__":
    main()
