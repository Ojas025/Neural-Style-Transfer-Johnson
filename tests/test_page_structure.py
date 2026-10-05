"""Assert the page is built as a demo site, not a README.

The second section was originally README-shaped: a paper-to-code table of file
paths, a <pre> block of the layer stack, and a table of deliberate deviations.
Those are documentation artifacts. The replacement is a single scroll with
drawn diagrams, following the structure real explainer pages use.

Research basis for these assertions, measured from live pages:
- 11 of 11 explainer/demo pages are single-scroll; no page uses a
  task-vs-explanation tab split, so there must be no role="tablist".
- 0 of 11 pages show a paper-to-code file table; the strings must be absent.
- Mermaid has 0 precedent on ML pages; diagrams must be hand-authored inline
  SVG carrying class="nb-diagram".
- CNN Explorer annotates tensor shapes inline next to the live thing
  ("Input (5,5) After-padding (5,5) Output (4,4)"); shapes must appear as
  visible text, not only inside a <pre>.
- reiinakano's browser demo discloses download size in prose before the user
  commits to a download; a size disclosure must be present.
- Accessibility tree: the GitHub link is icon-only, so it needs an
  accessible name.
"""
import os
import re

import pytest

INDEX = os.path.join("web", "index.html")
APP = os.path.join("web", "app.js")
CSS = os.path.join("web", "style.css")


@pytest.fixture(scope="module")
def html() -> str:
    assert os.path.isfile(INDEX), "web/index.html missing"
    return open(INDEX).read()


# --- structure -------------------------------------------------------------


def test_is_a_single_scroll_not_a_tabbed_app(html: str) -> None:
    """11/11 real demo pages are single-scroll; no task/explanation tabs."""
    assert 'role="tablist"' not in html, (
        "no real ML demo page splits 'try it' from 'how it works' into tabs; "
        "verified tab sets switch access modes or product lines, not task vs "
        "explanation"
    )
    assert 'role="tab"' not in html
    assert 'role="tabpanel"' not in html


def test_sections_are_ordered_demo_then_explanation(html: str) -> None:
    """CNN Explorer: visualisation at y=60, first heading far below it."""
    ids = re.findall(r'<section[^>]*id="([a-z-]+)"', html)
    assert ids, "expected semantic sections"
    assert ids[0] == "demo", f"demo should come first, got {ids}"
    assert "how" in ids, "expected a how-it-works section after the demo"
    assert ids.index("demo") < ids.index("how")


def test_demo_precedes_explanation_in_document_order(html: str) -> None:
    assert html.index('id="demo"') < html.index('id="how"')


# --- readme artifacts removed ---------------------------------------------


def test_paper_to_code_table_is_gone(html: str) -> None:
    assert "Paper to code" not in html
    for path in (
        "src/models/definitions",
        "src/utils/losses.py",
        "src/utils/utils.py",
        "src/train.py",
        "src/style.py",
    ):
        assert path not in html, f"file path {path} belongs in the README, not the site"


def test_no_pre_block(html: str) -> None:
    assert "<pre" not in html, (
        "the layer stack should be a drawn diagram, not a <pre> block; "
        "0 of the pages examined use one"
    )


def test_deviations_section_is_gone(html: str) -> None:
    assert "Deliberate deviations" not in html
    assert "deviation" not in html.lower()


def test_no_tables(html: str) -> None:
    """Both former tables were documentation. Diagrams replace them."""
    assert "<table" not in html, "documentation tables do not belong on the page"


# --- diagrams ---------------------------------------------------------------


def test_has_architecture_diagrams(html: str) -> None:
    diagrams = re.findall(r'<svg[^>]*class="[^"]*nb-diagram[^"]*"', html)
    assert len(diagrams) >= 3, f"expected at least 3 diagrams, found {len(diagrams)}"


def test_diagrams_are_inline_svg_not_mermaid(html: str) -> None:
    """0 Mermaid instances on any ML page examined."""
    assert "mermaid" not in html.lower(), (
        "Mermaid has no precedent on ML demo pages and reads as a software "
        "architecture diagram rather than a model diagram"
    )


def test_every_diagram_is_accessible(html: str) -> None:
    diagrams = re.findall(r"<svg\b.*?</svg>", html, re.S)
    diagrams = [d for d in diagrams if 'class="nb-diagram"' in d or "nb-diagram" in d]
    assert diagrams, "no diagrams found"
    for svg in diagrams:
        assert 'role="img"' in svg, "each diagram needs role=img"
        assert "<title" in svg, "each diagram needs a <title> for screen readers"
        assert "<desc" in svg, "each diagram needs a <desc> describing the dataflow"


def test_tensor_shapes_are_visible_text(html: str) -> None:
    """CNN Explorer annotates shapes inline: Input (5,5) Output (4,4)."""
    # Shapes must be visible copy, not trapped in a code block.
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    assert re.search(r"\b256\b", text), (
        "tensor shapes should be readable prose on the page, not markup-only"
    )


def test_the_512_running_size_is_stated_and_not_hidden(html: str) -> None:
    """The page must not claim 256 while running 512.

    The demo runs inference at 512x512 even though the weights were trained at
    256x256. That is a deliberate, measured choice, so it belongs in the copy.
    A visitor comparing the FAQ against the exported figure should not find the
    page quietly disagreeing with itself.
    """
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)

    assert re.search(r"\b512\b", text), (
        "the 512x512 inference size should be stated on the page, since it "
        "differs from the 256x256 training size and costs real time"
    )
    assert "256" in text, (
        "the 256x256 training size still belongs in the copy, so the difference "
        "between how the model was trained and how the demo runs is legible"
    )


def test_canvases_are_sized_for_the_inference_resolution(html: str) -> None:
    """The canvases must be able to hold a 512x512 result.

    A 256x256 canvas attribute silently letterboxes or scales the result down
    when the model returns 512, which is the resolution complaint repeating
    itself in the display path.
    """
    for canvas_id in ("input-canvas", "result-canvas"):
        match = re.search(
            rf'<canvas id="{canvas_id}" width="(\d+)" height="(\d+)"', html
        )
        assert match, f"#{canvas_id} not found with explicit dimensions"
        width, height = int(match.group(1)), int(match.group(2))
        assert (width, height) == (512, 512), (
            f"#{canvas_id} is {width}x{height}, expected 512x512 to match the "
            f"inference resolution"
        )


# --- content the research says real pages carry ------------------------------


def test_download_size_disclosed(html: str) -> None:
    """reiinakano's demo: 'your browser will download a model around ~6.6MB'.

    This page pulls a 14MB runtime plus 6.7MB per style, so the disclosure
    matters more here than in that precedent.
    """
    assert "MB" in html, "download size should be disclosed in prose"
    assert "download" in html.lower(), "say that something is downloaded"
    assert "upload" in html.lower() or "local" in html.lower() or "browser" in html.lower(), (
        "reassure the user their image stays local; reiinakano answers this "
        "as an FAQ entry"
    )


def test_has_faq_section_written_as_questions(html: str) -> None:
    """TF Playground and reiinakano both write the closing section as questions."""
    assert re.search(r"faq|questions", html, re.I), "expected an FAQ closing section"
    headings = re.findall(r"<h3[^>]*>([^<]+)</h3>", html)
    questions = [h for h in headings if h.strip().endswith("?")]
    assert len(questions) >= 2, (
        f"FAQ headings should be literal questions, found {questions}"
    )


def test_has_citation(html: str) -> None:
    """11/11 pages carry a citation, usually last."""
    assert "arxiv" in html.lower() or "Johnson" in html
    assert re.search(r"(19|20)\d{2}", html), "the paper year should be visible"


# --- icons ------------------------------------------------------------------


def test_github_link_uses_an_icon_not_a_text_label(html: str) -> None:
    """The repo link is an icon. A byline link to the profile is separate.

    Both exist by design: the byline credits a person in words, the corner
    link is an icon-only affordance to the repository. So this asserts on the
    links that carry an SVG, not on every github.com anchor.
    """
    repo_links = re.findall(
        r'<a[^>]*href="https://github\.com/Ojas025/Neural-Style-Transfer-Johnson"[^>]*>.*?</a>',
        html,
        re.S,
    )
    assert repo_links, "no link to the repository found"
    for markup in repo_links:
        assert "<svg" in markup, "the repo link should render an SVG icon"
        assert "aria-label" in markup, "an icon-only link needs an accessible name"
        assert ">Source on GitHub<" not in markup, (
            "a visible text label defeats the point of using an icon"
        )


def test_icon_only_links_all_have_names(html: str) -> None:
    for link in re.findall(r"<a\b[^>]*>(?:(?!</a>).)*?</a>", html, re.S):
        inner = re.sub(r"<svg.*?</svg>", "", link, flags=re.S).strip()
        if inner:
            continue
        assert "aria-label" in link, (
            f"icon-only link needs aria-label: {link[:70]}"
        )


# --- attribution ------------------------------------------------------------


def test_page_credits_the_builder_not_the_paper_authors(html: str) -> None:
    """The page must not imply Johnson et al. wrote it.

    They wrote the 2016 paper this implements. The page and the weights are the
    repository owner's work, so the builder has to be named as such and the
    paper cited as the source of the method.
    """
    assert "Built by" in html or "built by" in html, (
        "the page must credit whoever built it; Johnson et al. wrote the paper, "
        "not this implementation"
    )

    # The paper citation must be framed as a citation, not an authorship claim.
    assert re.search(
        r"(implement|implementation|reimplement)[^<]{0,80}Johnson"
        r"|Johnson[^<]{0,80}(paper|method|approach)",
        html,
        re.I,
    ), "the paper must be cited as the method being implemented"


def test_header_does_not_open_with_the_paper_authors(html: str) -> None:
    """First paragraph should describe the page, not cite the paper first."""
    lede = re.search(r'<p class="nb-lede">(.*?)</p>', html, re.S)
    assert lede, "expected a lede paragraph"
    text = re.sub(r"<[^>]+>", " ", lede.group(1))
    assert "Johnson" not in text, (
        "the opening paragraph should say what the page does; the paper "
        "citation belongs in the colophon, not the first thing a visitor reads"
    )


def test_no_orphaned_paper_byline_in_header_or_footer(html: str) -> None:
    """A bare 'Johnson, Alahi and Fei-Fei (2016)' as a byline reads as authorship."""
    for tag in re.findall(r"<footer[^>]*>.*?</footer>", html, re.S):
        text = re.sub(r"<[^>]+>", " ", tag)
        assert not re.match(
            r"\s*Johnson\b", text.strip()
        ), f"footer opens with the paper authors, implying they built it: {text[:60]}"


# --- spacing ----------------------------------------------------------------


def test_sections_have_vertical_separation() -> None:
    """Adjacent sections need a gap, or the page reads as one wall of content."""
    assert os.path.isfile(CSS), "web/style.css missing"
    css = open(CSS).read()

    assert re.search(r"(main\s*>?\s*)?section\s*\+\s*section", css) or (
        re.search(r"section\s*\{[^}]*margin-bottom", css)
    ), (
        "sections need explicit vertical spacing; consecutive .nb-card blocks "
        "with no gap run together into one mass"
    )


def test_headings_get_space_above(html: str) -> None:
    assert os.path.isfile(CSS)
    css = open(CSS).read()
    h2 = re.search(r"(^|\n)h2\s*\{([^}]*)\}", css)
    assert h2, "expected an h2 rule"
    assert "margin-top" in h2.group(2), (
        "section headings need space above them so they do not collide with "
        "the content above"
    )


def test_figures_and_diagrams_are_spaced(html: str) -> None:
    assert os.path.isfile(CSS)
    css = open(CSS).read()
    figure = re.search(r"\.nb-figure\s*\{([^}]*)\}", css)
    assert figure, "expected an .nb-figure rule"
    assert "margin" in figure.group(1), (
        "figures carry the diagrams; without a margin they butt against the "
        "prose and each other"
    )


def test_page_does_not_rely_on_default_heading_margins() -> None:
    """Default h2 margins are browser-dependent and too small for this style."""
    assert os.path.isfile(CSS)
    css = open(CSS).read()
    assert "margin-top" in css, "spacing should be set explicitly, not inherited"



def test_diagram_and_section_styles_exist() -> None:
    assert os.path.isfile(CSS), "web/style.css missing"
    css = open(CSS).read()
    assert ".nb-diagram" in css, "diagrams need styling"
    assert "prefers-reduced-motion" in css, (
        "the press animation must respect reduced-motion"
    )
    assert "forced-colors" in css, (
        "Windows High Contrast drops box-shadow, which erases the visual language"
    )


def test_no_tab_wiring_in_js() -> None:
    assert os.path.isfile(APP), "web/app.js missing"
    source = open(APP).read()
    assert "wireTabs" not in source, "there are no tabs to wire"
    assert "ArrowRight" not in source or "role=\"tab\"" not in html_of(APP), (
        "arrow-key tab handling should go away with the tabs"
    )


def html_of(path: str) -> str:
    return open(path).read()