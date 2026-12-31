"""Audit main.tex: LaTeX structure and every cell of the two validation tables."""

import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = HERE.parent / "artifacts"
MODELS = {
    "Transolver ": "baseline",
    r"\Hone{} ": "h1",
    r"\Htwo{} ": "h2",
    r"\Hthree ": "h3",
    r"\HS ": "s1",
    r"\HSS ": "s2",
}
LEVELS = ("00", "07", "09", "10")
PAIR_KEYS = ("volume_rel_l2", "surface_rel_l2", "abs_diff_cd", "abs_diff_cl")
PAIRS = ("07_vs_10", "00_vs_10")


def check_structure(text: str) -> None:
    body = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines())
    assert text.isascii()
    depth = 0
    for char in re.sub(r"\\[{}]", "", body):
        depth += (char == "{") - (char == "}")
        assert depth >= 0
    assert depth == 0
    odd = [p for p in body.split("\n\n") if len(re.findall(r"(?<!\\)\$", p)) % 2]
    assert not odd, odd
    stack: list[str] = []
    for kind, name in re.findall(r"\\(begin|end)\{([^}]+)\}", body):
        if kind == "begin":
            stack.append(name)
        else:
            assert stack.pop() == name
    assert not stack
    labels = Counter(re.findall(r"\\label\{([^}]+)\}", body))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", body))
    assert max(labels.values()) == 1 and refs <= set(labels), refs - set(labels)
    uncited = {x for x in labels if x.startswith(("fig:", "tab:"))} - refs
    assert not uncited, f"floats never cited in the text: {uncited}"
    cites = {
        key
        for group in re.findall(r"\\cite\{([^}]+)\}", body)
        for key in group.split(",")
    }
    assert cites == set(re.findall(r"\\bibitem\{([^}]+)\}", body))
    figures = set(re.findall(r"\\includegraphics\[[^]]*\]\{([^}]+)\}", body))
    assert figures <= {p.name for p in (HERE / "figures").glob("*.png")}
    swallowed = r"\\(?:Hone|Htwo|Hthree|HSS|HS|train) (?![&\\ ])\S*"
    assert not re.findall(swallowed, body), re.findall(swallowed, body)


def table_rows(text: str, label: str) -> list[str]:
    start = text.index(label + "}\n")
    return text[start : text.index("bottomrule", start)].splitlines()


def main() -> None:
    text = (HERE / "main.tex").read_text(encoding="utf-8")
    check_structure(text)
    summary = json.loads((ART / "level10_val" / "summary.json").read_text())
    metrics_a = (
        "volume_weighted_rel_l2",
        "surface_weighted_rel_l2",
        "abs_err_cd_vs_of",
    )
    checked, bad = 0, []

    def compare(tag: str, cells: list[str], values: list[float]) -> None:
        nonlocal checked
        assert len(cells) == len(values), (tag, cells)
        for cell, value in zip(cells, values, strict=True):
            checked += 1
            if f"{value:.{len(cell.split('.')[1])}f}" != cell:
                bad.append((tag, cell, value))

    for prefix, name in MODELS.items():
        a = summary["models"][name]["metric_a"]
        b = summary["models"][name]["metric_b"]
        lift = [a[lv]["val"]["abs_err_cl_vs_of"]["median"] for lv in ("07", "10")]
        expected = {
            "tab:mesh_levels": [
                a[lv]["val"][k]["median"] for k in metrics_a for lv in LEVELS
            ],
            "tab:val_progression": lift
            + [b[p]["val"][k]["median"] for p in PAIRS for k in PAIR_KEYS],
        }
        for label, values in expected.items():
            row = next(
                r for r in table_rows(text, label) if r.strip().startswith(prefix)
            )
            cells = re.findall(r"\d\.\d+", row.split("&", 1)[1])
            if label == "tab:val_progression":
                cells = cells[1:]
            compare(f"{label}/{name}", cells, values)
    floor = next(r for r in table_rows(text, "tab:val_progression") if "CFD floor" in r)
    compare(
        "floor",
        re.findall(r"\d\.\d+", floor),
        [summary["metric_c"][p]["val"][k]["median"] for p in PAIRS for k in PAIR_KEYS],
    )
    print(f"structure OK; {checked} cells checked; mismatches: {bad}")
    assert not bad, bad


if __name__ == "__main__":
    main()
