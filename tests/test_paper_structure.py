"""Stage 5 structural and content integrity tests for the self-contained Overleaf paper."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = PROJECT_ROOT / "paper"
SECTIONS_DIR = PAPER_DIR / "sections"

SIXTEEN_STUDIES: tuple[str, ...] = (
    "[2]",
    "[3]",
    "[4]",
    "[5]",
    "[7]",
    "[9]",
    "[11]",
    "[12]",
    "[13]",
    "[15]",
    "[16]",
    "[17]",
    "[19]",
    "[21]",
    "[23]",
    "[24]",
)

GROUP_04_IDS: tuple[str, ...] = (
    "UGR/8102/15",
    "UGR/5813/15",
    "UGR/6702/15",
    "UGR/3391/13",
    "UGR/9739/15",
    "UGR/8267/15",
)


def _all_tex_files() -> list[Path]:
    return sorted(PAPER_DIR.rglob("*.tex"))


def _strip_tex_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def test_lncs_documentclass_and_page1_roster() -> None:
    """Verify Springer LNCS class and Page 1 Group 04 Roster & metadata."""
    main_tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    assert r"\documentclass[runningheads]{llncs}" in main_tex
    assert "Dr. Beakal Gizachew" in main_tex
    assert "SECT-5311" in main_tex
    for member_id in GROUP_04_IDS:
        assert member_id in main_tex, f"Missing Group 04 ID {member_id} in main.tex"


def test_self_contained_paths_and_targets_exist() -> None:
    """Verify all \\input{} and \\includegraphics{} paths resolve inside paper/ and zero ../results exist."""
    tex_files = _all_tex_files()
    assert len(tex_files) >= 10

    input_pattern = re.compile(r"\\input\{([^}]+)\}")
    graphics_pattern = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")

    for tex_path in tex_files:
        raw = tex_path.read_text(encoding="utf-8")
        assert "../results" not in raw, f"Forbidden ../results path found in {tex_path}"
        cleaned = _strip_tex_comments(raw)

        for target in input_pattern.findall(cleaned):
            rel = target if target.endswith(".tex") else f"{target}.tex"
            resolved = (PAPER_DIR / rel).resolve()
            assert resolved.is_file(), f"Missing \\input target {target!r} referenced in {tex_path}"
            assert PAPER_DIR.resolve() in resolved.parents

        for gtarget in graphics_pattern.findall(cleaned):
            resolved = (PAPER_DIR / gtarget).resolve()
            assert resolved.is_file(), (
                f"Missing \\includegraphics target {gtarget!r} referenced in {tex_path}"
            )
            assert PAPER_DIR.resolve() in resolved.parents


def test_required_figures_and_tables_exist() -> None:
    """Verify extracted figures, generated architecture vectors, and stub tables/figures exist."""
    required_files = [
        PAPER_DIR / "figures" / "aau-logo.png",
        PAPER_DIR / "figures" / "flow.png",
        PAPER_DIR / "figures" / "vrc_gp_architecture.pdf",
        PAPER_DIR / "figures" / "vrc_gp_architecture.svg",
        PAPER_DIR / "figures" / "boxplots_r2_size.pdf",
        PAPER_DIR / "tables" / "benchmark_comparison.tex",
        PAPER_DIR / "tables" / "ablation_study.tex",
    ]
    for ds in ("I.12.1", "I.14.3", "I.14.4", "I.39.1", "II.3.24", "II.38.14"):
        required_files.append(PAPER_DIR / "figures" / f"convergence_{ds}.pdf")

    for path in required_files:
        assert path.is_file() and path.stat().st_size > 0, f"Missing or empty required artifact: {path}"


def test_all_25_references_and_16_studies_preserved() -> None:
    """Verify all 25 bibitems and all 16 reviewed studies [2]..[24] remain intact."""
    refs_text = (SECTIONS_DIR / "references.tex").read_text(encoding="utf-8")
    bibitems = re.findall(r"\\bibitem\{ref(\d+)\}", refs_text)
    assert [int(n) for n in bibitems] == list(range(1, 26))
    # Verify spacing before \url on [2] and [8] (no immediate non-whitespace character before \url)
    assert re.search(r"\S\\url\{", refs_text) is None, "Missing whitespace/newline before \\url{...}"

    review_text = (SECTIONS_DIR / "review.tex").read_text(encoding="utf-8")
    matrix_text = (SECTIONS_DIR / "comparative-matrix.tex").read_text(encoding="utf-8")

    for study_tag in SIXTEEN_STUDIES:
        assert study_tag in review_text, f"Study {study_tag} missing from review.tex"
        assert study_tag in matrix_text, f"Study {study_tag} missing from comparative-matrix.tex"


def test_section2_defects_fixed() -> None:
    """Verify all known Phase 1 Section 2 defects and draft notes have been removed."""
    all_sec2 = "\n".join(
        (SECTIONS_DIR / fname).read_text(encoding="utf-8")
        for fname in ("objective.tex", "inclusion-exclusion.tex", "review.tex", "comparative-matrix.tex")
    )

    forbidden_snippets = (
        "Until the precise tables",
        "Please refer to the original results tables",
        "Detailed level-wise",
        "3.Few studies",
        "A determines the weighting",
        "Table 6 compares",
        "Proposed Method (Target)",
    )
    for snippet in forbidden_snippets:
        assert snippet not in all_sec2, f"Unresolved Section 2 defect snippet found: {snippet!r}"

    objective_text = (SECTIONS_DIR / "objective.tex").read_text(encoding="utf-8")
    assert objective_text.count("PUBYEAR > 2022") == 1
    assert objective_text.count("PUBYEAR < 2027") == 1

    review_text = (SECTIONS_DIR / "review.tex").read_text(encoding="utf-8")
    assert r"$\lambda$ determines the weighting" in review_text

    matrix_text = (SECTIONS_DIR / "comparative-matrix.tex").read_text(encoding="utf-8")
    assert "VRC-GP (Proposed)" in matrix_text
    # Final VRC-GP row must have 5 checkmarks
    vrc_row_match = re.search(r"VRC-GP \(Proposed\).*?\\\\", matrix_text, flags=re.DOTALL)
    assert vrc_row_match is not None
    assert vrc_row_match.group(0).count(r"\checkmark") == 5


def test_intro_contributions_phrase_and_structure() -> None:
    """Verify intro.tex includes the exact required contributions sentence."""
    intro_text = (SECTIONS_DIR / "intro.tex").read_text(encoding="utf-8")
    assert "The main contributions of this work are summarized as follows:" in intro_text


def test_abstract_word_count_and_constraints() -> None:
    """Verify abstract prose is 150-250 words with zero citations and zero math derivations."""
    raw = (SECTIONS_DIR / "abstract.tex").read_text(encoding="utf-8")
    assert r"\cite" not in raw
    assert r"\begin{equation" not in raw
    assert r"\[" not in raw
    assert re.search(r"\[\d+\]", raw) is None, "Numeric bracket citation found in abstract.tex"

    cleaned = _strip_tex_comments(raw)
    cleaned = re.sub(r"\\begin\{abstract\}|\\end\{abstract\}", "", cleaned)
    cleaned = re.sub(r"\\keywords\{[^}]*\}", "", cleaned)
    # Strip remaining LaTeX commands while keeping their inner text
    cleaned = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", cleaned)
    cleaned = cleaned.replace("{", " ").replace("}", " ").replace("~", " ")

    words = [w for w in re.split(r"\s+", cleaned.strip()) if w]
    word_count = len(words)
    assert 150 <= word_count <= 250, f"Abstract word count {word_count} outside [150, 250]"
