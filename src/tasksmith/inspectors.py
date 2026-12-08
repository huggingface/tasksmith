"""Zero-dependency structured artifact inspectors for binary workspace and deliverable files.

Provides host-side and in-sandbox stdlib inspection for OOXML workbooks (`.xlsx`),
SQLite databases (`.sqlite`, `.sqlite3`, `.db`), and Word documents (`.docx`) so
Track 2 authoring, sandbox observation, repair, and blind parity review never operate
blind to workbook schemas, empty policy cells, or formula outputs.
"""

from __future__ import annotations

import contextlib
import sqlite3
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

INSPECTABLE_BINARY_SUFFIXES = frozenset({".xlsx", ".sqlite", ".sqlite3", ".db", ".docx"})


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _read_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    strings: list[str] = []
    for child in root:
        if _local_tag(child.tag) != "si":
            continue
        parts = [
            elem.text or ""
            for elem in child.iter()
            if _local_tag(elem.tag) == "t" and elem.text is not None
        ]
        strings.append("".join(parts))
    return strings


def _workbook_sheet_targets(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    names = set(zf.namelist())
    if "xl/workbook.xml" not in names:
        return []
    rels: dict[str, str] = {}
    if "xl/_rels/workbook.xml.rels" in names:
        rel_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        for elem in rel_root:
            if _local_tag(elem.tag) != "Relationship":
                continue
            rid = elem.attrib.get("Id")
            target = elem.attrib.get("Target")
            if rid and target:
                norm = target.lstrip("/")
                if not norm.startswith("xl/"):
                    norm = f"xl/{norm}"
                rels[rid] = norm

    wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
    sheets: list[tuple[str, str]] = []
    for elem in wb_root.iter():
        if _local_tag(elem.tag) != "sheet":
            continue
        title = elem.attrib.get("name", "Sheet")
        rid = None
        for k, v in elem.attrib.items():
            if k == "id" or k.endswith("}id"):
                rid = v
                break
        target = rels.get(rid or "", "")
        if target and target in names:
            sheets.append((title, target))
    return sheets


def _format_cell_value(cell: ET.Element, shared_strings: list[str]) -> str:
    cell_type = cell.attrib.get("t", "")
    formula_el = None
    value_el = None
    inline_el = None
    for child in cell:
        tag = _local_tag(child.tag)
        if tag == "f":
            formula_el = child
        elif tag == "v":
            value_el = child
        elif tag == "is":
            inline_el = child

    val_str: str | None = None
    if cell_type == "s" and value_el is not None and value_el.text is not None:
        with contextlib.suppress(ValueError, IndexError):
            val_str = shared_strings[int(value_el.text)]
    elif cell_type == "inlineStr" and inline_el is not None:
        val_str = "".join(
            e.text or ""
            for e in inline_el.iter()
            if _local_tag(e.tag) == "t" and e.text is not None
        )
    elif cell_type == "b" and value_el is not None:
        val_str = "TRUE" if value_el.text == "1" else "FALSE"
    elif value_el is not None and value_el.text is not None:
        val_str = value_el.text

    if formula_el is not None:
        f_txt = (formula_el.text or "").strip()
        if not f_txt and formula_el.attrib.get("t") == "shared":
            f_txt = f"<shared_formula si={formula_el.attrib.get('si', '?')}>"
        prefix = f"={f_txt}" if f_txt else "=<empty_formula>"
        if val_str is not None:
            return f"{prefix} [cached={val_str}]"
        return f"{prefix} [cached=NONE]"
    return "" if val_str is None else val_str


def inspect_xlsx(
    path: Path,
    *,
    max_rows_per_sheet: int = 35,
    max_chars: int = 8000,
) -> str:
    """Render sheet names, exact cell coordinates, formulas, and values from an `.xlsx` file."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            shared = _read_shared_strings(zf)
            sheets = _workbook_sheet_targets(zf)
            if not sheets:
                return f"[xlsx {path.name}: no worksheets found]"

            lines: list[str] = [
                f"[xlsx structured preview: {path.name} ({path.stat().st_size} bytes), sheets={[s[0] for s in sheets]}]"
            ]
            for title, target in sheets:
                root = ET.fromstring(zf.read(target))
                rows_out: list[tuple[int, list[tuple[str, str]]]] = []
                max_row_num = 0
                for elem in root.iter():
                    if _local_tag(elem.tag) != "row":
                        continue
                    r_attr = elem.attrib.get("r", "")
                    r_num = int(r_attr) if r_attr.isdigit() else (max_row_num + 1)
                    cells: list[tuple[str, str]] = []
                    for c in elem:
                        if _local_tag(c.tag) != "c":
                            continue
                        coord = c.attrib.get("r", "")
                        rendered = _format_cell_value(c, shared)
                        if rendered != "":
                            cells.append((coord, rendered))
                    if cells:
                        max_row_num = max(max_row_num, r_num)
                        rows_out.append((r_num, cells))

                first_coord = rows_out[0][1][0][0] if rows_out else "EMPTY"
                last_coord = rows_out[-1][1][-1][0] if rows_out else "EMPTY"
                lines.append(
                    f"Sheet `{title}`: populated_rows={len(rows_out)}, "
                    f"max_populated_row={max_row_num}, bounds={first_coord}..{last_coord}"
                )
                for r_num, cells in rows_out[:max_rows_per_sheet]:
                    row_fmt = ", ".join(f"{coord}={val!r}" for coord, val in cells)
                    lines.append(f"  row {r_num}: {row_fmt}")
                if len(rows_out) > max_rows_per_sheet:
                    lines.append(
                        f"  ... ({len(rows_out) - max_rows_per_sheet} additional rows omitted)"
                    )

            text = "\n".join(lines)
            if len(text) > max_chars:
                return text[: max_chars - 24] + "\n...[xlsx preview truncated]"
            return text
    except (OSError, zipfile.BadZipFile, ET.ParseError, KeyError, ValueError) as exc:
        return f"[xlsx preview error for {path.name}: {type(exc).__name__}: {exc}]"


def inspect_sqlite(
    path: Path,
    *,
    max_rows_per_table: int = 8,
    max_chars: int = 6000,
) -> str:
    """Render table schemas, row counts, and sample rows from a SQLite database read-only."""
    try:
        uri = f"file:{path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            cur = conn.cursor()
            tables = cur.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            lines = [
                f"[sqlite structured preview: {path.name} ({path.stat().st_size} bytes), tables={[t[0] for t in tables]}]"
            ]
            for name, ddl in tables:
                safe = name.replace('"', '""')
                count = cur.execute(f'SELECT COUNT(*) FROM "{safe}"').fetchone()[0]
                lines.append(f"Table `{name}` (rows={count}): {ddl}")
                sample = cur.execute(
                    f'SELECT * FROM "{safe}" LIMIT {max_rows_per_table}'
                ).fetchall()
                for row in sample:
                    lines.append(f"  {row!r}")
                if count > max_rows_per_table:
                    lines.append(f"  ... ({count - max_rows_per_table} more rows)")
        finally:
            conn.close()
        text = "\n".join(lines)
        if len(text) > max_chars:
            return text[: max_chars - 26] + "\n...[sqlite preview truncated]"
        return text
    except (OSError, sqlite3.Error) as exc:
        return f"[sqlite preview error for {path.name}: {type(exc).__name__}: {exc}]"


def inspect_docx(path: Path, *, max_chars: int = 6000) -> str:
    """Render paragraph and table text from an OOXML `.docx` document."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if "word/document.xml" not in zf.namelist():
                return f"[docx {path.name}: missing word/document.xml]"
            root = ET.fromstring(zf.read("word/document.xml"))
            paragraphs: list[str] = []
            for elem in root.iter():
                if _local_tag(elem.tag) != "p":
                    continue
                txt = "".join(
                    e.text or ""
                    for e in elem.iter()
                    if _local_tag(e.tag) == "t" and e.text is not None
                ).strip()
                if txt:
                    paragraphs.append(txt)
            header = f"[docx structured preview: {path.name} ({path.stat().st_size} bytes), paragraphs={len(paragraphs)}]"
            text = header + "\n" + "\n".join(paragraphs)
            if len(text) > max_chars:
                return text[: max_chars - 24] + "\n...[docx preview truncated]"
            return text
    except (OSError, zipfile.BadZipFile, ET.ParseError, KeyError) as exc:
        return f"[docx preview error for {path.name}: {type(exc).__name__}: {exc}]"


def inspect_artifact(path: Path, *, max_chars: int = 8000) -> str | None:
    """Return a structured text preview for supported binary fixtures, or `None` if unsupported."""
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        return inspect_xlsx(path, max_chars=max_chars)
    if suffix in {".sqlite", ".sqlite3", ".db"}:
        return inspect_sqlite(path, max_chars=max_chars)
    if suffix == ".docx":
        return inspect_docx(path, max_chars=max_chars)
    return None


# Self-contained stdlib snapshot script run inside `observe_solution_in_sandbox` (HF Sandbox or local).
# Emits structured `.xlsx` (plus optional LibreOffice-recalculated values), `.sqlite`, and `.docx`
# previews alongside UTF-8 text previews so Stage 3 never receives `preview: ""` for workbooks.
SANDBOX_OBSERVE_SNAPSHOT_PY = r"""import contextlib, hashlib, json, pathlib, shutil, sqlite3, subprocess, tempfile, xml.etree.ElementTree as ET, zipfile

TEXT_EXTS = {
    ".json", ".csv", ".txt", ".log", ".md", ".yaml", ".yml", ".jsonl",
    ".tsv", ".xml", ".sql", ".ini", ".conf", ".sh", ".py", ".toml", ".rst",
}

def _ltag(tag):
    return tag.rsplit("}", 1)[1] if "}" in tag else tag

def _inspect_xlsx(path, max_rows=35, max_chars=7000):
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            shared = []
            if "xl/sharedStrings.xml" in names:
                for ch in ET.fromstring(zf.read("xl/sharedStrings.xml")):
                    if _ltag(ch.tag) == "si":
                        shared.append("".join(e.text or "" for e in ch.iter() if _ltag(e.tag) == "t" and e.text is not None))
            rels = {}
            if "xl/_rels/workbook.xml.rels" in names:
                for ch in ET.fromstring(zf.read("xl/_rels/workbook.xml.rels")):
                    if _ltag(ch.tag) == "Relationship":
                        rid, tgt = ch.attrib.get("Id"), ch.attrib.get("Target")
                        if rid and tgt:
                            norm = tgt.lstrip("/")
                            rels[rid] = norm if norm.startswith("xl/") else f"xl/{norm}"
            sheets = []
            if "xl/workbook.xml" in names:
                for el in ET.fromstring(zf.read("xl/workbook.xml")).iter():
                    if _ltag(el.tag) == "sheet":
                        rid = next((v for k, v in el.attrib.items() if k == "id" or k.endswith("}id")), "")
                        tgt = rels.get(rid, "")
                        if tgt in names:
                            sheets.append((el.attrib.get("name", "Sheet"), tgt))
            lines = [f"[xlsx: {path.name}, sheets={[s[0] for s in sheets]}]"]
            for title, tgt in sheets:
                root = ET.fromstring(zf.read(tgt))
                rows = []
                max_r = 0
                for el in root.iter():
                    if _ltag(el.tag) != "row":
                        continue
                    ra = el.attrib.get("r", "")
                    rn = int(ra) if ra.isdigit() else max_r + 1
                    cells = []
                    for c in el:
                        if _ltag(c.tag) != "c":
                            continue
                        coord = c.attrib.get("r", "")
                        ct = c.attrib.get("t", "")
                        fe = ve = ie = None
                        for sub in c:
                            st = _ltag(sub.tag)
                            if st == "f": fe = sub
                            elif st == "v": ve = sub
                            elif st == "is": ie = sub
                        vs = None
                        if ct == "s" and ve is not None and ve.text is not None:
                            with contextlib.suppress(Exception): vs = shared[int(ve.text)]
                        elif ct == "inlineStr" and ie is not None:
                            vs = "".join(e.text or "" for e in ie.iter() if _ltag(e.tag) == "t" and e.text is not None)
                        elif ct == "b" and ve is not None:
                            vs = "TRUE" if ve.text == "1" else "FALSE"
                        elif ve is not None and ve.text is not None:
                            vs = ve.text
                        if fe is not None:
                            ft = (fe.text or "").strip()
                            ren = f"={ft} [cached={vs if vs is not None else 'NONE'}]"
                        else:
                            ren = "" if vs is None else vs
                        if ren != "":
                            cells.append((coord, ren))
                    if cells:
                        max_r = max(max_r, rn)
                        rows.append((rn, cells))
                lines.append(f"Sheet `{title}` (rows={len(rows)}, max_row={max_r}):")
                for rn, cells in rows[:max_rows]:
                    lines.append("  row " + str(rn) + ": " + ", ".join(f"{k}={v!r}" for k, v in cells))
            txt = "\n".join(lines)
            return txt[:max_chars]
    except Exception as exc:
        return f"[xlsx inspect error: {exc}]"

def _recalc_xlsx_preview(path):
    lo = shutil.which("libreoffice") or shutil.which("soffice")
    if not lo:
        return ""
    try:
        with tempfile.TemporaryDirectory(prefix="ts-recalc-") as td:
            out_dir = pathlib.Path(td) / "out"
            out_dir.mkdir()
            cp = pathlib.Path(td) / path.name
            shutil.copy2(path, cp)
            proc = subprocess.run(
                [lo, f"-env:UserInstallation={(pathlib.Path(td) / 'prof').as_uri()}", "--headless", "--convert-to", "xlsx", "--outdir", str(out_dir), str(cp)],
                capture_output=True, text=True, timeout=45, check=False,
            )
            recalc = out_dir / path.name
            if proc.returncode == 0 and recalc.is_file():
                return "\n[libreoffice_recalculated]\n" + _inspect_xlsx(recalc, max_rows=30, max_chars=4500)
    except Exception:
        pass
    return ""

def _inspect_sqlite(path, max_chars=5000):
    try:
        conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            tables = cur.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
            lines = [f"[sqlite: {path.name}, tables={[t[0] for t in tables]}]"]
            for name, ddl in tables:
                safe = name.replace('"', '""')
                cnt = cur.execute(f'SELECT COUNT(*) FROM "{safe}"').fetchone()[0]
                lines.append(f"Table `{name}` (rows={cnt}): {ddl}")
                for row in cur.execute(f'SELECT * FROM "{safe}" LIMIT 6').fetchall():
                    lines.append(f"  {row!r}")
            return "\n".join(lines)[:max_chars]
        finally:
            conn.close()
    except Exception as exc:
        return f"[sqlite inspect error: {exc}]"

def _inspect_docx(path, max_chars=5000):
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if "word/document.xml" not in zf.namelist():
                return ""
            root = ET.fromstring(zf.read("word/document.xml"))
            paras = ["".join(e.text or "" for e in el.iter() if _ltag(e.tag) == "t" and e.text is not None).strip() for el in root.iter() if _ltag(el.tag) == "p"]
            paras = [p for p in paras if p]
            return (f"[docx: {path.name}, paragraphs={len(paras)}]\n" + "\n".join(paras))[:max_chars]
    except Exception as exc:
        return f"[docx inspect error: {exc}]"

import sys
ws = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace")
do_recalc = len(sys.argv) > 2 and sys.argv[2] == "--recalc"
out = {}
for p in sorted(ws.rglob("*")):
    if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
        continue
    rel = p.relative_to(ws).as_posix()
    raw = p.read_bytes()
    suf = p.suffix.lower()
    if suf in TEXT_EXTS:
        preview = raw[:12000].decode("utf-8", "ignore")
    elif suf == ".xlsx":
        preview = _inspect_xlsx(p)
        if do_recalc:
            preview = (preview + _recalc_xlsx_preview(p))[:12000]
    elif suf in {".sqlite", ".sqlite3", ".db"}:
        preview = _inspect_sqlite(p)
    elif suf == ".docx":
        preview = _inspect_docx(p)
    else:
        preview = ""
    out[rel] = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "preview": preview}
print(json.dumps(out))
"""
