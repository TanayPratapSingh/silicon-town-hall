"""Silicon Town Hall app. Run: streamlit run app/streamlit_app.py

Behind a password; every page carries the simulated banner. The sidebar switch "Demo mode" starts ON and then
FakeLLM template text stands in for every profile, turn and comment, so nothing costs money.
"""

import hmac
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root, so `app` and `townhall` import

import pandas as pd
import streamlit as st

from app import charts, core
from townhall import config
from townhall.report import score

BANNER = "Simulated residents. Not public comment."
PAGES = ["Community", "Policy", "Run meetings", "Report", "Saved scenarios"]
BLURBS = {"Community": "Draw residents from real Census records. Each one gets a simulated profile.",
          "Policy": "The plan residents read. Search it the way they will, page by page.",
          "Run meetings": "Residents meet, read the plan, argue and write comments. All simulated.",
          "Report": "Who to reach in person, what residents raised and where.",
          "Saved scenarios": "Replay a meeting, see what residents remember, compare runs, delete them."}
DIMS = {"neighborhood": "Neighborhood", "age_band": "Age", "race_ethnicity": "Race and ethnicity",
        "tenure": "Own or rent", "income_band": "Income", "disability": "Disability", "commute": "Commute"}
STANCE = {"support": ("blue", ":material/thumb_up:"), "oppose": ("red", ":material/thumb_down:"),
          "mixed": ("gray", ":material/balance:")}
PRESET_CHOICE, UPLOAD_CHOICE = "I-81 impact statement (preset, already indexed)", "Upload a PDF"
SEARCHES = ["noise during construction", "displacement and relocation", "air quality", "the community grid"]
CSS = """<style>
/* the amber belongs to the simulated label alone; 8.6:1 */
.sth-sim {background: #fcf0d4; color: #5a3f00; border-left: 3px solid #c8901f; border-radius: .3rem;
  padding: .35rem .85rem; font-size: .98rem; margin-bottom: .5rem;}
.st-key-head {border-bottom: 1px solid #d5dbe2; padding-bottom: 1.1rem; margin-bottom: .5rem;}
.sth-title {font-weight: 500; font-size: 2.1rem; line-height: 1.1; margin: 0 0 .3rem;}
.sth-sub {color: #4a5562; font-size: 1.06rem; max-width: 40em; line-height: 1.5;}
.sth-gate {font-weight: 500; font-size: 2.6rem; line-height: 1.05; margin: 0 0 .5rem;}
.sth-brand {font-weight: 600; font-size: 1.45rem; line-height: 1.1;}
.sth-tag {font-style: italic; font-size: .95rem; color: #4a5562; margin: .2rem 0 1rem;}
/* the rail: one row per step, a ring with the step number, the step's state under its name (a check once done).
   Each row is the radio option and its caption; the label's ::after stretches its click target over the caption. */
.st-key-page [role="radiogroup"] {gap: .15rem; width: 100%;}
.st-key-page [role="radiogroup"] > div {position: relative; width: 100%; box-sizing: border-box; padding: .45rem .6rem .5rem; border-radius: .3rem;}
.st-key-page [role="radiogroup"] > div:hover {background: #e7ebef;}
.st-key-page [role="radiogroup"] > div[data-selected="true"] {background: #fff; box-shadow: inset 3px 0 0 #1c5cab;}
.st-key-page [role="radiogroup"] > div:has(input:focus-visible) {outline: 2px solid #1c5cab; outline-offset: 1px;}
.st-key-page [data-testid="stRadioOption"] {margin: 0;}
.st-key-page [data-testid="stRadioOption"]::after {content: ""; position: absolute; inset: 0;}
.st-key-page [data-testid="stRadioOption"] > div > div:first-child {display: none;}
.st-key-page [data-testid="stRadioOption"] strong {display: inline-grid; place-items: center; width: 1.5rem;
  height: 1.5rem; margin-right: .55rem; border: 1px solid #7d8a99; border-radius: 50%; font-size: .85rem;
  font-weight: 600; vertical-align: 1px;}
.st-key-page [role="radiogroup"] > div:has([aria-label="check icon"]) strong {border-color: #1c5cab; color: #1c5cab;}
.st-key-page [role="radiogroup"] > div[data-selected="true"] strong {background: #1c5cab; border-color: #1c5cab;
  color: #fff;}
.st-key-page [data-testid="stRadioCaption"] {margin: .1rem 0 0 2.05rem;}
.st-key-page [data-testid="stRadioCaption"] p {font-size: .9rem; line-height: 1.3;}
.st-key-page [data-testid="stRadioCaption"] [aria-label="check icon"] {margin-left: -1.15rem; width: 1.15rem;
  font-size: .95rem !important; color: #1c5cab;}
.st-key-page [role="radiogroup"] > div:last-child {margin-top: 1.1rem;}
.st-key-page [role="radiogroup"] > div:last-child::before {content: ""; position: absolute; top: -.6rem; left: .6rem;
  right: .6rem; border-top: 1px solid #d5dbe2;}
.st-key-page [role="radiogroup"] > div:last-child [data-testid="stRadioCaption"] {display: none;}
/* one summary strip instead of a card per number */
.st-key-stats {gap: 0 !important;}
.st-key-stats [data-testid="stMetric"] {padding: 0 1.2rem; border-left: 1px solid #d5dbe2;}
.st-key-stats [data-testid="stMetricValue"] {font-size: 2rem;}
@media (max-width: 640px) {
  .st-key-stats {display: grid !important; grid-template-columns: 1fr 1fr; row-gap: .9rem !important;}
  .st-key-stats [data-testid="stMetric"] {border-left: 0; padding: 0 .3rem;}
}
.st-key-stats > div:first-child [data-testid="stMetric"] {border-left: 0;}
.sth-sum {margin: 0 0 1rem;}
.sth-sum div {display: flex; justify-content: space-between; gap: 1rem; padding: .5rem 0; border-bottom: 1px solid #e4e8ed;}
.sth-sum dt {color: #4a5562;}
.sth-sum dd {margin: 0; font-weight: 600; text-align: right;}
.sth-legend {display: flex; flex-wrap: wrap; gap: 1.1rem; font-size: .92rem; color: #4a5562; margin: .4rem 0 .2rem;}
.sth-swatch {display: inline-block; width: .8rem; height: .8rem; border-radius: 2px; margin-right: .35rem;
  vertical-align: -1px;}
/* Garamond's default figures are oldstyle; counts and tables read better in lining, even width figures */
[data-testid="stMetricValue"], [data-testid="stMarkdownContainer"] table, .sth-legend, .sth-sum dd, .st-key-page strong {
  font-variant-numeric: lining-nums tabular-nums;}
/* WCAG AA: Streamlit fades captions to 60% (4.2:1); full strength is 7.6:1 */
div[data-testid="stCaptionContainer"] {opacity: 1; color: #4a5562;}
/* field edges at 3.5:1 so each box is visible, and a 2px edge in the action blue on focus */
[data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"], [data-testid="stNumberInputContainer"],
[data-testid="stSelectbox"] div:has(> input), [data-testid="stMultiSelect"] div:has(> input) {
  border-color: #7d8a99 !important;}
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stTextAreaRootElement"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within, [data-testid="stSelectbox"] div:has(> input:focus),
[data-testid="stMultiSelect"] div:has(> input:focus) {border-color: #1c5cab !important; box-shadow: 0 0 0 1px #1c5cab;}
/* help icons are at least 24px to tap */
[data-testid="stTooltipHoverTarget"] > button {min-width: 24px; min-height: 24px;}
</style>"""


def md(text):
    """Plain text for st.markdown: a dollar sign there starts LaTeX."""
    return str(text).replace("$", "\\$")


def tenure(value):
    """Short badge text for a Census tenure value; the table keeps the full wording."""
    return ("Owner" if value.startswith("Owned") else "Renter" if value == "Rented"
            else "Group quarters" if value.startswith("N/A") else md(value))


def go(page):
    """Button callback that switches the sidebar page; callbacks run before the radio is drawn."""
    return lambda: st.session_state.update(page=page)


def hero(page, actions=(5, 2)):
    """The page's title row; returns the right hand column, where the page puts its own controls."""
    with st.container(key="head"):
        text, right = st.columns(actions, vertical_alignment="bottom")
        text.markdown(f'<div class="sth-title" role="heading" aria-level="1">{page}</div>'
                      f'<div class="sth-sub">{BLURBS[page]}</div>', unsafe_allow_html=True)
    return right


def stats(pairs):
    """One strip of numbers: [(label, value, help or None)]."""
    with st.container(key="stats", horizontal=True, border=True):
        for label, value, tip in pairs:
            st.metric(label, value, help=tip)


def summary(pairs):
    st.markdown('<dl class="sth-sum">' + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in pairs)
                + "</dl>", unsafe_allow_html=True)


def nav_label(page):
    """Fixed labels: Streamlit keeps a radio's value as its label text, so the changing state goes in step_notes."""
    return f":material/folder_open: {page}" if page == "Saved scenarios" else f"**{PAGES.index(page) + 1}** {page}"


def step_notes():
    """The state of each step, shown under its name in the rail; a check marks a step that is done."""
    n = len(st.session_state.get("residents") or [])
    saved = len(core.list_scenarios())
    notes = [(n, f"{n} residents sampled" if n else "Not sampled yet"),
             (True, md(st.session_state.get("policy", core.I81)["topic"])),
             (st.session_state.get("current"), "Ran this session" if st.session_state.get("current") else "Not run yet"),
             (saved, f"{saved} saved run{'' if saved == 1 else 's'}" if saved else "Nothing run yet")]
    return [f":material/check: {text}" if done else text for done, text in notes] + [""]


def expected_password():
    """st.secrets on Streamlit Cloud, else APP_PASSWORD from .env."""
    if st.secrets.load_if_toml_exists() and "APP_PASSWORD" in st.secrets:
        return str(st.secrets["APP_PASSWORD"])
    return config.APP_PASSWORD


def gate():
    """Stops the script until the right password is typed; nothing else renders before that."""
    if st.session_state.get("authed"):
        return
    _, mid, _ = st.columns([1, 1.5, 1])
    with mid:
        st.space("large")
        st.markdown('<div class="sth-gate" role="heading" aria-level="1">Silicon Town Hall</div>'
                    '<div class="sth-sub">Try a draft policy on simulated residents built from Census records, '
                    'and see who it misses, before the public meeting.</div>', unsafe_allow_html=True)
        st.space("small")
        with st.container(border=True):
            expected = expected_password()
            if not expected:
                st.error("APP_PASSWORD is not set, so the app stays locked.")
                st.stop()
            typed = st.text_input("Password", type="password", placeholder="Team password", autocomplete="current-password")
            if typed and hmac.compare_digest(typed.encode(), expected.encode()):
                st.session_state.authed = True
                st.rerun()
            if typed:
                st.error("Wrong password.")
    st.stop()


def pick_scenario(label, saved, index=0, key=None):
    """Selectbox over saved scenarios by id; returns the scenario."""
    by_id = {s["id"]: s for s in saved}
    sid = st.selectbox(label, list(by_id), index=index, key=key,
                       format_func=lambda i: f"{by_id[i]['name']} ({by_id[i]['date'][:16].replace('T', ' ')} UTC)")
    return by_id[sid]


def show(chart, empty="Nothing to chart yet."):
    if chart is None:
        st.caption(empty)
    else:
        # Garamond's small x-height needs larger chart text than the theme's default to read at the same size
        # Streamlit's chart theme grays axis and legend text to 3.7:1; INK is 7.6:1
        ink = {"labelColor": charts.INK, "titleColor": charts.INK}
        st.altair_chart(chart.configure_axis(labelFontSize=14, titleFontSize=14, **ink).configure_legend(
            labelFontSize=14, **ink).configure_text(fontSize=14), width="stretch")


def legend(items):
    st.markdown('<div class="sth-legend">' + "".join(
        f'<span><span class="sth-swatch" style="background:{color}"></span>{label}</span>' for color, label in items)
        + "</div>", unsafe_allow_html=True)


def map_block(residents, rows, also):
    """Neighborhood map filled by simulated minus expected residents, with its legend and what it leaves out.
    also: where the same counts are as text, since the map is a canvas a keyboard or screen reader cannot read."""
    features = core.neighborhood_shapes()
    if not features:
        return st.caption("The neighborhood map could not be loaded: it comes from the City of Syracuse open data "
                          "and needs the network once.")
    hood_rows = [r for r in rows if r["dimension"] == "neighborhood"]
    st.pydeck_chart(charts.neighborhood_map(features, hood_rows), height=470)
    if any(r["expected"] is not None for r in hood_rows):
        under, mid, over = (f"rgb{c}" for c in charts.POLES)
        legend([(under, "Fewer simulated residents than the Census implies"), (mid, "About as many"), (over, "More")])
        st.caption(also)
    else:
        st.caption("Population shares are not available, so every neighborhood is gray; hover for counts.")
    names = {f["properties"]["NAME"] for f in features}
    off = sum(r["neighborhood"] not in names for r in residents)
    if off:
        st.caption(f"{off} simulated residents live outside the neighborhood map and are not drawn.")


def representation_block(rows, key):
    dims = [d for d in DIMS if any(r["dimension"] == d for r in rows)]
    dim = st.pills("Compare on", dims, default="age_band" if "age_band" in dims else dims[0], format_func=DIMS.get,
                   key=key) or dims[0]
    picked = [{"label": r["group"], "simulated": r["simulated"], "expected": r["expected"]}
              for r in rows if r["dimension"] == dim]
    show(charts.representation(picked))
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame(picked).rename(columns={"label": "Group", "simulated": "Simulated residents",
                                                          "expected": "Census expected"}), hide_index=True)
    if all(r["expected"] is None for r in picked):
        st.caption("Census shares are not available, so only the simulated counts are drawn.")


def resident_cards(residents, limit=24):
    hoods = sorted({r["neighborhood"] for r in residents})
    pick = st.pills("Neighborhood", hoods, selection_mode="multi", key="card_hoods")
    shown = [r for r in residents if not pick or r["neighborhood"] in pick]
    for start in range(0, min(len(shown), limit), 3):
        for col, r in zip(st.columns(3), shown[start:start + 3]):
            with col.container(border=True):
                st.markdown(f"**:material/person: {r['resident_id']}**, {md(r['neighborhood'])}")
                st.markdown(f":gray-badge[{r['age']} years] :gray-badge[{md(r['sex'])}] "
                            f":blue-badge[{tenure(r['tenure'])}]")
                st.caption(md(r.get("profile", "")))
                review = r.get("stereotype_review", {})
                if review.get("flagged") or review.get("keyword_flags"):
                    st.markdown(":orange-badge[:material/flag: Stereotype check flagged this profile]")
    if len(shown) > limit:
        st.caption(f"Showing {limit} of {len(shown)}. The Table tab lists everyone.")


def real_model(free):
    return not free and bool(config.OPENAI_API_KEY)


def community_page(free):
    hero("Community")
    place_col, n_col, seed_col, go_col = st.columns([3, 1.2, 1.2, 1.4], vertical_alignment="bottom")
    place = place_col.selectbox("Community", list(core.PRESETS))
    n = n_col.number_input("Residents", min_value=1, max_value=300, value=20)
    seed = seed_col.number_input("Draw number", min_value=0, value=0,
                                 help="The same number draws the same residents, so a run can be repeated.")
    clicked = go_col.button("Sample residents", key="sample", type="primary", icon=":material/casino:",
                            width="stretch")
    need = core.profile_estimate(int(n))
    if real_model(free):
        st.caption(f"Real model: writing {int(n)} profiles costs about ${need['dollars']:.2f} at list price and "
                   f"stops at ${need['cap']:.2f}.")
    if clicked:
        state, puma = core.PRESETS[place]
        llm = core.make_llm(free, need["max_calls"], need["cap"])
        with st.spinner("Sampling Census records and writing profiles"):
            residents, meta = core.sample_community(state, puma, int(n), int(seed), llm)
        st.session_state.residents = residents
        st.session_state.community = {"community": place, "state": state, "puma": puma, "residents": int(n),
                                      "seed": int(seed), **meta, "profile_usage": core.usage(llm)}
    residents = st.session_state.get("residents")
    if not residents:
        st.info("Pick how many residents, then sample. Residents are real Census records with simulated profiles.",
                icon=":material/info:")
        return
    c = st.session_state.community
    shares, _ = core.population(c["state"], c["puma"])
    rows = core.representation(residents, shares)
    missing = [r for r in rows if r["simulated"] == 0 and (r["expected"] or 0) >= 0.5]
    ages = [r["age"] for r in residents]
    stats([("Simulated residents", len(residents), None),
           ("Neighborhoods", len({r["neighborhood"] for r in residents}), None),
           ("Median age", f"{statistics.median(ages):g}", None),
           ("Renters", f"{sum(r['tenure'] == 'Rented' for r in residents) / len(residents):.0%}", None),
           ("Missing groups", len(missing) if shares else "not known",
            "Census groups that imply at least half a resident at this size but got no simulated one.")])
    st.caption(f"{c['community']}, {c['residents']} residents, draw number {c['seed']}. Census: "
               f"{c['census_source']}. Profiles: {residents[0]['profile_written_by']}")
    where, who, people, table = st.tabs(["Map", "Who they are", "Residents", "Table"])
    with where:
        map_block(residents, rows, "The same counts as a table: Who they are, compared on neighborhood, then Table view.")
    with who:
        representation_block(rows, key="community_dim")
    with people:
        resident_cards(residents)
    with table:
        st.dataframe(core.resident_table(residents), hide_index=True)


def policy_page():
    hero("Policy")
    policy = st.session_state.get("policy", core.I81)
    choice = st.radio("Policy", [PRESET_CHOICE, UPLOAD_CHOICE], index=int(policy["kind"] == "upload"),
                      horizontal=True)
    if choice == PRESET_CHOICE:
        policy = st.session_state.policy = core.I81
    else:
        if not core.can_index():  # the online demo's slim install has no embedding models
            return st.info("Indexing a new PDF needs the full install, so uploads run on the team's computer. "
                           "The I-81 impact statement is already indexed there.", icon=":material/cloud_off:")
        uploaded = st.file_uploader("Policy PDF", type="pdf")
        if uploaded and st.button("Index this PDF", key="index", type="primary", icon=":material/upload_file:"):
            try:
                with st.spinner("Indexing every page as text and as a page image"):
                    policy = st.session_state.policy = core.index_upload(uploaded.name, uploaded.getvalue())
            except ValueError as e:
                st.error(str(e))
        for up in core.uploads():
            name_col, del_col = st.columns([5, 1], vertical_alignment="center")
            name_col.markdown(f":material/draft: {md(up['name'])}")
            if del_col.button("Delete", key=f"delete_upload_{up['doc_id']}", icon=":material/delete:"):
                core.delete_upload(up["doc_id"])  # the PDF, its index and its page images
                if policy.get("doc_id") == up["doc_id"]:
                    st.session_state.policy = core.I81
                st.rerun()
        if policy["kind"] != "upload":
            st.info("Upload a PDF and index it. It goes into its own collection, apart from the I-81 index. "
                    "Delete removes the PDF, its index and its page images from this computer.")
            return
    if not core.index_ready(policy["db_dir"]):
        return st.info(f"**Using:** {md(policy['name'])}. Search needs its index (724 MB for the I-81 statement), "
                       "which stays on the team's computer, so it is off here. The saved real runs, their reports "
                       "and the outreach briefs work.", icon=":material/cloud_off:")
    st.markdown(f":material/description: **{md(policy['name'])}**, {core.page_count(policy['db_dir'])} pages indexed")
    if policy.get("pages_without_text"):
        st.warning(f"{policy['pages_without_text']} pages have no text layer and were not OCRed; residents can "
                   "find them only through page image search.")
    query = st.text_input("Search the policy", placeholder="Ask what a resident would look for",
                          icon=":material/search:")
    suggestion = st.pills("Or try", SEARCHES, key="try")
    query = query or suggestion
    if query:
        for rank, hit in enumerate(core.get_retriever(policy["db_dir"]).search(query, k=5, mode="both", llm=None), 1):
            with st.container(border=True):
                thumb, text = st.columns([1, 5])
                if Path(hit.image_path).exists():
                    thumb.image(hit.image_path, width=130)
                text.markdown(f"**{hit.file}, page {hit.page}**")
                text.write(md(hit.text[:600]))
                text.caption(ranking(rank, hit.stage_scores))


def ranking(rank, stages):
    """How retrieval placed a page: its place in each search, then the reranker's score (the milestone's 'explicit
    reranking shown')."""
    parts = [f"{name} #{stages[key]}" for key, name in (("text_rank", "text search"), ("image_rank", "page image search"))
             if stages.get(key)]
    if stages.get("cross_encoder") is not None:
        parts.append(f"cross encoder {stages['cross_encoder']:.2f}")
    if stages.get("vision") is not None:
        parts.append(f"vision {stages['vision']:.1f}")
    return f"Result {rank}" + (": " + ", then ".join(parts) if parts else "")


def run_page(free, vision):
    hero("Run meetings")
    policy = st.session_state.get("policy", core.I81)
    if not core.index_ready(policy["db_dir"]):  # the online demo: no index, so no meeting could cite the policy
        st.info("Meetings need the policy index, which runs on the team's computer. The real runs are saved: open "
                "Saved scenarios to replay and compare them, or Report to read them.", icon=":material/cloud_off:")
        st.button("Open Saved scenarios", on_click=go("Saved scenarios"), icon=":material/folder_open:")
        return
    residents = st.session_state.get("residents")
    if not residents:
        st.info("Sample residents on the Community page first.", icon=":material/info:")
        st.button("Go to Community", on_click=go("Community"), icon=":material/groups:")
        return
    setup, panel = st.columns([1.7, 1], gap="large")
    with setup:
        st.markdown(f":material/description: **{md(policy['name'])}**")
        group_by = st.radio("Meet by", list(core.GROUPINGS), format_func=core.GROUPINGS.get, horizontal=True,
                            key="group_by")
        groups = core.meeting_groups(residents, group_by)
        chosen = st.multiselect("Meetings", list(groups), default=list(groups),
                                format_func=lambda g: f"{g} ({len(groups[g])} resident{'' if len(groups[g]) == 1 else 's'})")
        rounds_col, name_col = st.columns([1, 3])
        rounds = rounds_col.number_input("Rounds", min_value=1, max_value=5, value=1)
        name = name_col.text_input("Scenario name", value=f"{policy['topic']} test")
        change = st.text_area("Try a change: describe an edit to the policy. Residents hear it as part of the "
                              "policy; the indexed document is not edited.")
    attending = sum(len(groups[g]) for g in chosen)
    need = core.run_estimate(len(chosen), attending, int(rounds), vision)
    with panel, st.container(border=True):
        summary([("Residents attending", f"{attending} of {len(residents)}"),
                 ("Meetings", len(chosen) * int(rounds)), ("Rounds", int(rounds)),
                 ("Cost", f"about ${need['dollars']:.2f}" if real_model(free) else "none, demo mode")])
        if real_model(free):
            st.caption(f"List price estimate from the pilot runs; the run stops at ${need['cap']:.2f}.")
        if st.button("Run meetings", key="run", disabled=not chosen, type="primary", icon=":material/play_arrow:",
                     width="stretch"):
            llm = core.make_llm(free, need["max_calls"], need["cap"])
            bar = st.progress(0.0, text="Starting")

            def progress(done, total, rnd, hood):
                bar.progress(done / total, text=f"Round {rnd}: {hood} (meeting {done + 1} of {total})")

            scenario = core.run_scenario(name, residents, policy, chosen, int(rounds), llm, vision=vision, change=change,
                                         community=st.session_state.get("community"), on_progress=progress,
                                         group_by=group_by)
            bar.progress(1.0, text="Done")
            st.session_state.current = scenario["id"]
            if scenario["status"] != "complete":
                st.error(f"The run {scenario['status']}. What finished was saved.")
            st.success(f"Saved scenario {scenario['name']}.")
            st.button("Open the report", on_click=go("Report"), type="primary", icon=":material/insights:",
                      width="stretch")
            if scenario["usage"]["meetings"]["real_calls"]:
                st.caption(f"Real model use: {scenario['usage']['meetings']}")


def latest_comments(scenario):
    latest = {m["neighborhood"]: m["comments"] for m in scenario["meetings"]}  # as run_scenario reports them
    return [c for comments in latest.values() for c in comments]


def kpis(scenario, report):
    stances = Counter(c.get("stance") for c in latest_comments(scenario))
    topics = len(report["tables"][0]["rows"])
    stats([("Simulated residents", len(scenario["residents"]), None),
           ("Simulated comments", report.get("comments", sum(stances.values())), None),
           ("Topics raised", f"{topics} of {len(core.cb.load())}",
            "NYSDOT Appendix A topics that at least one simulated comment raised."),
           ("Support / oppose", f"{stances['support']} / {stances['oppose']}",
            f"Stance of each simulated comment after the meeting; also {stances['mixed']} mixed and "
            f"{stances['undecided']} undecided.")])


def render_pilot_scores(scenario):
    """The recorded I-81 pilot scores, the only place where real comments exist to score against."""
    scores = core.pilot_scores() if scenario["settings"]["policy_kind"] == "preset" else None
    if scores is None:
        return st.caption("Pilot scores exist only for the I-81 pilot, where the real comments are known.")
    st.caption(scores["label"])
    if not scores["scores"]:
        return
    runs = scores["scores"]
    meeting, others = runs.get("meeting", {}), {n: s for n, s in runs.items() if n != "meeting"}
    best = max((n for n in others if others[n].get("topic_coverage") is not None),
               key=lambda n: others[n]["topic_coverage"], default=None)
    if meeting.get("topic_coverage") is not None and best:
        rest = " and ".join(f"{charts.CONDITIONS.get(n, n).lower()} {s['topic_coverage']:.1%}"
                            for n, s in others.items() if s.get("topic_coverage") is not None)
        st.info(f"In the recorded pilot, the meeting's comments raised {meeting['topic_coverage']:.1%} of the topics "
                f"in the real comments. The comparisons raised: {rest}.", icon=":material/lightbulb:")
    left, right = st.columns(2)
    with left:
        st.markdown("**Real topics raised** (higher is closer)")
        show(charts.score_bars(runs, "topic_coverage", "Share of real topics raised", ".0%"))
    with right:
        st.markdown("**Topic mix gap** (0 is the same mix, 1 none in common)")
        show(charts.score_bars(runs, "topic_mix_gap", "Jensen Shannon distance", ".2f"))
    with_counts = [n for n, s in runs.items() if s.get("real_topic_counts")]
    if with_counts:
        st.markdown("**What real commenters raised, and what simulated residents raised**")
        pick = st.segmented_control("Simulated condition", with_counts, default=with_counts[0],
                                    format_func=lambda n: charts.CONDITIONS.get(n, n), key="pilot_condition")
        names = {t["code"]: t["topic"] for t in core.cb.load()}
        show(charts.real_vs_simulated(runs[pick or with_counts[0]], names))
    with st.expander("Table view and definitions"):
        pct = lambda v: "pending" if v is None else f"{v:.1%}"
        st.dataframe(pd.DataFrame([{"condition": name.replace("_", " "), "real topics raised": pct(s.get("topic_coverage")),
                                    "topic mix gap": s.get("topic_mix_gap")} for name, s in runs.items()]),
                     hide_index=True)
        st.caption("Real topics raised: share of the topics in the real comments that at least one simulated comment "
                   "raised. Topic mix gap: 0 is the same mix of topics, 1 is no topic in common. Conditions: the "
                   "meeting; one model with no personas; the same residents writing without the meeting.")


def render_reach(scenario, report):
    reach = report.get("reach")
    if not report["reach_in_person"]:
        return st.success("Nobody flagged.", icon=":material/check_circle:")
    if reach is None:  # scenarios saved before the charts carry only the sentences
        return st.markdown("\n".join(f"- {md(item)}" for item in core.reach_lines(report)))
    sentences, chart = st.columns([1, 1.5], gap="large")
    with sentences:
        st.markdown("\n".join(f"- {md(item)}" for item in core.reach_lines(report)))
    with chart:
        top = reach[:12]
        show(charts.representation([{"label": f"{DIMS.get(e['dimension'], e['dimension'])}: {e['group']}",
                                     "simulated": e["simulated_residents"], "expected": e["expected_residents"]}
                                    for e in top]))
        st.caption(f"The {len(top)} biggest shortfalls of {len(reach)} flagged groups; the list beside it has all.")
    settings = scenario["settings"]
    if "state" in settings:
        shares, _ = core.population(settings["state"], settings["puma"])
        map_block(scenario["residents"], core.representation(scenario["residents"], shares),
                  "The list above names every flagged neighborhood and group as text.")


def render_group_gaps(scenario, report, real, dim):
    """Proposal: reports show group by group where simulated concerns differ from real ones (I-81 only)."""
    if not real or not report.get("comment_codes"):
        return
    gaps = score.group_gaps(report["comment_codes"], scenario["residents"], real).get(dim, {})
    if gaps:
        st.dataframe(pd.DataFrame([{"group": g, "simulated comments": v["comments"],
                                    "topic mix gap to the real comments": v["topic_mix_gap"]}
                                   for g, v in sorted(gaps.items(), key=lambda kv: -(kv[1]["topic_mix_gap"] or 0))]),
                     hide_index=True, column_config={"topic mix gap to the real comments": st.column_config.NumberColumn(
                         format="%.2f")})
        st.caption("Pilot numbers. 0 is the same topic mix as the real I-81 comments, 1 is none in common. Groups "
                   "with fewer than 3 simulated comments are left out.")


def render_topics(scenario, report, real):
    rows = report["tables"]
    st.header("Topics raised")
    show(charts.topic_bars(rows[0]["rows"]), "No simulated comment raised a codebook topic.")
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame(rows[0]["rows"]), hide_index=True)
    matrix = report.get("matrix")
    st.header("Topics by neighborhood")
    if matrix is not None:
        show(charts.heatmap([m for m in matrix if m["dimension"] == "neighborhood"]))
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame(rows[1]["rows"]), hide_index=True)
    st.header("Topics by group")
    if matrix is not None:
        dims = [d for d in DIMS if d != "neighborhood" and any(m["dimension"] == d for m in matrix)]
        if dims:
            dim = st.pills("Group by", dims, default=dims[0], format_func=DIMS.get, key="group_dim") or dims[0]
            show(charts.heatmap([m for m in matrix if m["dimension"] == dim]))
            render_group_gaps(scenario, report, real, dim)
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame(rows[2]["rows"]), hide_index=True)


def render_samples(report):
    merged = {}  # the analyst samples per topic, so one comment can come back under several topics
    for c in report["sample_comments"]:
        merged.setdefault((c["resident_id"], c["text"]), {**c, "topics": []})["topics"].append(c.get("topic"))
    topics = sorted({t for c in merged.values() for t in c["topics"] if t})
    pick = st.pills("Filter by topic", topics, selection_mode="multi", key="sample_topics")
    for c in merged.values():
        if pick and not set(pick) & set(c["topics"]):
            continue
        color, icon = STANCE.get(c["stance"], ("gray", ":material/chat:"))
        with st.chat_message(c["resident_id"], avatar=icon):
            st.markdown(f"**SIMULATED** comment by {c['resident_id']}, {md(c['neighborhood'])} "
                        f":{color}-badge[{c['stance']}] " + " ".join(f":violet-badge[topic: {md(t)}]"
                                                                     for t in c["topics"] if t))
            st.markdown(md(c["text"]))
            st.caption(f"Cited: {c['cited']}")


def render_report(scenario):
    report = scenario["report"]
    if scenario["status"] != "complete":
        st.error(f"This run {scenario['status']}")
    if report is None:
        return st.error("This scenario has no report: "
                        f"{scenario.get('report_error', 'building it failed after the meetings were saved')}.")
    kpis(scenario, report)
    with st.expander("About these numbers"):
        st.caption(report["label"])
    reach, topics, comments, check = st.tabs(["Who to reach in person", "Topics", "Simulated comments",
                                              "Check against real comments"])
    with reach:
        render_reach(scenario, report)
    with topics:
        render_topics(scenario, report, core.real_topic_counts(scenario))
    with comments:
        render_samples(report)
    with check:
        render_pilot_scores(scenario)


def report_page():
    right = hero("Report", actions=(2, 3))
    saved = core.list_scenarios()
    if not saved:
        st.info("Run the meetings first.", icon=":material/info:")
        return
    ids = [s["id"] for s in saved]
    current = st.session_state.get("current")
    with right:
        pick, brief = st.columns([2.2, 1], vertical_alignment="bottom")
        with pick:
            scenario = pick_scenario("Scenario", saved, index=ids.index(current) if current in ids else 0)
        if scenario["report"] is not None:
            brief.download_button("Download brief", core.outreach_brief(scenario), key="brief", width="stretch",
                                  file_name=f"outreach_brief_{scenario['id']}.md", mime="text/markdown",
                                  type="primary", icon=":material/download:",
                                  help="The outreach brief: who to reach, concerns by neighborhood and sample "
                                       "comments, labeled simulated, as a Markdown file.")
    render_report(scenario)


def replay(s):
    """A meeting transcript as a chat, one bubble per turn, avatar by stance."""
    meetings = s["meetings"]
    if not meetings:
        return st.caption("No meeting finished in this scenario.")
    labels = [f"Round {m['round']}, {m['neighborhood']}" for m in meetings]
    i = labels.index(st.selectbox("Meeting", labels, key="replay_meeting")) if len(meetings) > 1 else 0
    m, by_id = meetings[i], {r["resident_id"]: r for r in s["residents"]}
    agenda, summary = st.columns([3, 2])
    with agenda.container(border=True):
        st.markdown("**Agenda** (SIMULATED)")
        st.markdown("\n".join(f"{n}. {md(item)}" for n, item in enumerate(m["agenda"], 1)))
    with summary.container(border=True):
        st.markdown("**Summary** (SIMULATED)")
        st.caption(md(m["summary"]))
    items = list(dict.fromkeys(t.get("agenda_item") for t in m["transcript"] if t.get("agenda_item")))
    pick = st.pills("Agenda item", items, key=f"replay_item_{i}") if len(items) > 1 else None
    for t in m["transcript"]:
        if pick and t.get("agenda_item") != pick:
            continue
        r = by_id.get(t["resident_id"], {})
        color, icon = STANCE.get(t["stance"], ("gray", ":material/chat:"))
        with st.chat_message(t["resident_id"], avatar=icon):
            who = ", ".join(x for x in (r.get("age") and f"{r['age']} years", r.get("tenure") and tenure(r["tenure"])) if x)
            st.markdown(f"**{t['resident_id']}**, {md(t['neighborhood'])}" + (f", {who}" if who else "")
                        + f" :{color}-badge[{t['stance']}] :gray-badge[SIMULATED]")
            st.markdown(md(t["text"]))
            st.caption(f"Cited: {core.cite(t['cited_pages'])}")
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame([{"label": "SIMULATED", "resident_id": t["resident_id"], "stance": t["stance"],
                                    "text": t["text"], "cited": core.cite(t["cited_pages"])} for t in m["transcript"]]),
                     hide_index=True)


def saved_page():
    right = hero("Saved scenarios", actions=(2, 3))
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    saved = core.list_scenarios()
    if not saved:
        st.info("No saved scenarios.", icon=":material/info:")
        return
    with right:
        s = pick_scenario("Scenario", saved, key="view")
    sid = s["id"]
    names = ["Meeting replay", "Memories"] + (["Compare"] if len(saved) > 1 else []) + ["Settings", "Delete"]
    tabs = dict(zip(names, st.tabs(names)))
    watch, remember, settings, remove = (tabs[n] for n in ("Meeting replay", "Memories", "Settings", "Delete"))
    with watch:
        replay(s)
    with settings:
        st.json(s["settings"])
    with remember:
        st.caption("What each simulated resident carries into the next round (SIMULATED).")
        rows = core.memories(sid)
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            rid = st.selectbox("Resident", sorted({r["resident_id"] for r in rows}), key="memory_resident")
            if st.button("Delete this resident's memories", key="delete_resident", icon=":material/person_remove:"):
                st.session_state.flash = f"Deleted {core.delete_memories(sid, rid)} memories of {rid}."
                st.rerun()
        else:
            st.caption("No memories saved in this scenario.")
    with remove, st.container(border=True):
        st.markdown(":material/warning: **Deleting cannot be undone.** Memories are removed with secure delete.")
        sure = st.checkbox("I understand deleting cannot be undone.", key="sure")
        if st.button("Delete all memories in this scenario", key="delete_memories", disabled=not (sure and rows)):
            st.session_state.flash = f"Deleted {core.delete_memories(sid)} memories."
            st.rerun()
        if st.button("Delete this scenario, its report and its memories", key="delete_scenario", disabled=not sure,
                     type="primary"):
            core.delete_scenario(sid)
            st.session_state.flash = f"Deleted scenario {s['name']}."
            st.rerun()

    if "Compare" in tabs:
        with tabs["Compare"]:
            compare(saved)


def compare(saved):
    for col, default in zip(st.columns(2), (0, 1)):
        with col, st.container(border=True):
            other = pick_scenario("Scenario", saved, index=default, key=f"compare{default}")
            st.caption(f"Change: {other['settings']['proposed_change'] or 'none'}")
            stances = Counter(c.get("stance") for c in latest_comments(other))
            st.markdown(", ".join(f"**{stances[s]}** {s}" for s in ("support", "mixed", "oppose", "undecided")))
            if other["report"] is None:
                st.error("This scenario has no report: building it failed after the meetings were saved.")
            else:
                show(charts.topic_bars(other["report"]["tables"][0]["rows"], compact=True),
                     "No simulated comment raised a codebook topic.")


st.set_page_config(page_title="Silicon Town Hall", page_icon=":material/account_balance:", layout="wide")
st.html(CSS)
gate()
core.seed_demo()  # online demo only (SILICON_DEMO=1): the committed real runs
# The page runs before the rail is drawn, so each step's note already counts what this run did. Widget values
# come from session state, where Streamlit keeps them between runs.
page = st.session_state.get("page", PAGES[0])
free = st.session_state.get("free", True)
vision = real_model(free) and st.session_state.get("vision", False)
st.markdown(f'<div class="sth-sim" role="note">{BANNER}</div>', unsafe_allow_html=True)
try:
    {"Community": lambda: community_page(free), "Policy": policy_page, "Run meetings": lambda: run_page(free, vision),
     "Report": report_page, "Saved scenarios": saved_page}[page]()
finally:
    with st.sidebar:
        st.markdown('<div class="sth-brand">Silicon Town Hall</div>'
                    '<div class="sth-tag">Simulated residents for planning teams</div>', unsafe_allow_html=True)
        st.radio("Page", PAGES, key="page", format_func=nav_label, captions=step_notes(), label_visibility="collapsed",
                 width="stretch")
        st.divider()
        free = st.toggle("Demo mode (no API cost)", value=True, key="free",
                         help="On: template text stands in for the model, so nothing costs money. Off: a real model "
                              "writes, and each action shows its cost and stops at a dollar cap.")
        if not free:
            if config.OPENAI_API_KEY:
                st.warning(f"Real model {config.RESIDENT_MODEL}: every call costs money.")
                st.checkbox("Vision model reranks page images (10 more calls per search)", key="vision")
            else:
                st.warning("No OPENAI_API_KEY is set, so demo mode stays on.")
