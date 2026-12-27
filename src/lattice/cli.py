"""`lattice` command line: a thin wrapper over the Python API."""

from __future__ import annotations

import functools
import json
import os
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from lattice import __version__
from lattice.project import Project, ProjectError

app = typer.Typer(
    name="lattice",
    help="Turn raw text into a table of calibrated yes/no attributes with Laya.\n\n"
         "Start with [cyan]lattice init your_file.csv[/], then [cyan]lattice status[/] tells you the next "
         "step: init -> label -> check -> run -> results (and improve, to fine-tune weak questions).",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    rich_markup_mode="rich",
)
EVERYDAY = "Everyday"
STEPS = "Step by step (power users)"
console = Console()
err = Console(stderr=True)

# ---- shared options --------------------------------------------------------------------------
TextCol = Annotated[str | None, typer.Option("--text-col", "-t", help="Column holding the text.")]
IdCol = Annotated[str | None, typer.Option("--id-col", help="Column holding a unique row id (default: row number).")]
CtxCols = Annotated[list[str] | None, typer.Option("--context-col", "-c",
                                                    help="Extra column shown to the model (repeatable).")]
Sheet = Annotated[str | None, typer.Option("--sheet", help="XLSX sheet name.")]
BackendOpt = Annotated[str | None, typer.Option(
    "--backend", envvar="LATTICE_BACKEND",
    help="Model backend: laya (default) or fake (no model download; for trying the CLI and tests).")]
DeviceOpt = Annotated[str | None, typer.Option("--device", help="cpu, cuda, mps (default: auto).")]
JsonOpt = Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")]
ModelOpt = Annotated[str | None, typer.Option(
    "--model", envvar="LATTICE_LABEL_MODEL", help="Claude model for --auto labelling (default: claude-opus-5-6).")]
OptFile = Annotated[Path | None, typer.Argument(help="Data file. Default: the project's (lattice.yaml).",
                                                 show_default=False)]
OptSpec = Annotated[Path | None, typer.Argument(help="Spec file. Default: the project's (lattice.yaml).",
                                                 show_default=False)]


def _handle_errors(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from lattice.autolabel import AutoLabelError
        from lattice.data import DataError
        from lattice.expr import ExprError
        from lattice.runner import RunError
        from lattice.spec import SpecError

        try:
            return fn(*args, **kwargs)
        except FileNotFoundError as e:
            err.print(f"[bold red]error:[/] {escape(str(e))}")
            if Project.find() is None:
                err.print("  tip: start a project with [cyan]lattice init <your file>[/], then commands need no "
                          "file names; [cyan]lattice status[/] shows the next step.")
            raise typer.Exit(2) from None
        except (SpecError, DataError, ExprError, RunError, FileExistsError, ImportError, ValueError,
                AutoLabelError) as e:
            err.print(f"[bold red]error:[/] {escape(str(e))}")
            raise typer.Exit(2) from None

    return wrapper


# ---- project defaults --------------------------------------------------------------------------
def _project(required: bool = False) -> Project | None:
    proj = Project.find()
    if proj is None and required:
        raise ProjectError("no lattice.yaml in this folder or its parents. Start a project with "
                           "`lattice init <your data file>` (CSV, XLSX, JSONL, TXT or Parquet).")
    return proj


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def _data_args(file: Path | None, text_col, id_col, context_cols, sheet):
    """Fill what the user left out from the project, when the file is the project's data file."""
    proj = _project()
    if file is None:
        if proj is None:
            raise ProjectError("no data file given, and no lattice.yaml here or in a parent folder. Pass the "
                               "file, or start a project with `lattice init <your data file>`.")
        file = proj.data_path
    if proj is not None and _same_file(file, proj.data_path):
        text_col = text_col or proj.text_col
        id_col = id_col or proj.id_col
        context_cols = context_cols or proj.context_cols
        sheet = sheet or proj.sheet
    return file, text_col, id_col, context_cols, sheet


def _spec_arg(spec: Path | None) -> Path:
    if spec is not None:
        return spec
    proj = _project()
    if proj is None:
        raise ProjectError("no spec given, and no lattice.yaml here or in a parent folder. Pass the spec file, "
                           "or start a project with `lattice init <your data file>`.")
    if not proj.spec_path.is_file():
        raise FileNotFoundError(f"the project's spec {proj.rel(proj.spec_path)} does not exist; create it with "
                                "`lattice init --template reviews|feedback|custom`")
    return proj.spec_path


def _backend_device(backend: str | None, device: str | None) -> tuple[str | None, str | None]:
    proj = _project()
    if proj is not None:
        backend = backend or proj.backend
        device = device or proj.device
    return backend, device


def _load_ds(file: Path | None, text_col, id_col, context_cols, sheet):
    from lattice.data import Dataset

    file, text_col, id_col, context_cols, sheet = _data_args(file, text_col, id_col, context_cols, sheet)
    return Dataset.load(file, text_col=text_col, id_col=id_col, context_cols=context_cols or [], sheet=sheet)


def _tagger(spec_path: Path, backend: str | None, device: str | None, calibration: Path | None = None,
            allow_mismatch: bool = False):
    from lattice.tagger import Tagger

    backend, device = _backend_device(backend, device)
    kw: dict[str, Any] = {}
    if device and (backend or "laya") == "laya":
        kw["device"] = device
    return Tagger(spec_path, calibration=calibration, backend=backend, allow_mismatch=allow_mismatch, **kw)


def _default_calibration(spec_path: Path, strict: bool = True) -> Path | None:
    """The project's calibration for this spec, if it exists; an error if it is for older questions."""
    proj = _project()
    if proj is None:
        return None
    cal = proj.calibration_path(spec_path)
    if not cal.is_file():
        return None
    if strict:
        from lattice.spec import Spec
        from lattice.workflow import load_calibration

        if load_calibration(cal).spec_hash != Spec.load(spec_path).hash():
            raise ProjectError(f"the questions in {proj.rel(spec_path)} changed since they were measured; run "
                               "`lattice check` to measure them again (or pass --allow-mismatch)")
    return cal


def _latest_output() -> Path:
    proj = _project()
    out = proj.latest_output() if proj is not None else None
    if out is None:
        raise FileNotFoundError("no results yet: run `lattice run` first" if proj is not None
                                else "no tagged file given")
    return out


def _print_json(obj: Any) -> None:
    sys.stdout.write(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def _df_table(df, title: str | None = None, max_text: int = 60) -> Table:
    t = Table(title=title, show_lines=False)
    for c in df.columns:
        t.add_column(str(c), overflow="fold")
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            s = f"{v:.2f}" if isinstance(v, float) else str(v)
            if c == "text" and len(s) > max_text:
                s = s[: max_text - 1] + "…"
            cells.append(s)
        t.add_row(*cells)
    return t


def _answers_table(df, spec, title: str | None = None, max_text: int = 70) -> Table:
    """One line per row: the yes attributes, unsure ones, choice/scale values, review flag."""
    t = Table(title=title, show_lines=True)
    t.add_column("id", no_wrap=True)
    t.add_column("text", ratio=3)
    t.add_column("answers", ratio=4)
    t.add_column("review", no_wrap=True)
    yes_no = [a.id for a in spec.attributes if a.type == "yes_no"]
    others = [a.id for a in spec.attributes if a.type != "yes_no"] + [d.id for d in spec.derived]
    for _, r in df.iterrows():
        text = str(r["text"])
        text = text if len(text) <= max_text else text[: max_text - 1] + "…"
        yes = [k for k in yes_no if r[f"attr_{k}"] == "yes"]
        unsure = [k for k in yes_no if r[f"attr_{k}"] == "unsure"]
        parts = []
        if yes:
            parts.append("[green]yes:[/] " + ", ".join(yes))
        if unsure:
            parts.append("[yellow]unsure:[/] " + ", ".join(unsure))
        parts += [f"{k}=[cyan]{r[f'attr_{k}']}[/]" for k in others]
        t.add_row(str(r["id"]), text, "\n".join(parts) or "[dim]all no[/]", "⚑" if r["needs_review"] else "")
    return t


# ---- commands -------------------------------------------------------------------------------
@app.command(rich_help_panel=STEPS)
def version() -> None:
    """Print the Lattice version."""
    console.print(f"lattice {__version__}")


@app.command(rich_help_panel=STEPS)
@_handle_errors
def profile(file: OptFile = None, text_col: TextCol = None, id_col: IdCol = None, context_col: CtxCols = None,
            sheet: Sheet = None, sample: Annotated[int, typer.Option(help="Sample rows to show.")] = 30,
            seed: int = 0, as_json: JsonOpt = False) -> None:
    """Row count, length distribution, context-limit overflow, languages, duplicates and a sample."""
    from lattice.data import profile as do_profile

    ds = _load_ds(file, text_col, id_col, context_col, sheet)
    p = do_profile(ds, sample_n=sample, seed=seed)
    if as_json:
        _print_json(p.to_dict())
        return
    console.print(f"[bold]{ds.path}[/]  text column: [cyan]{ds.text_col}[/]")
    console.print(f"rows {p.rows}  ·  empty {p.empty_texts}  ·  exact duplicates {p.duplicate_texts}")
    tk = p.tokens
    console.print(f"est. tokens: mean {tk['mean']:.0f}  p50 {tk['p50']:.0f}  p90 {tk['p90']:.0f}  "
                  f"p99 {tk['p99']:.0f}  max {tk['max']:.0f}")
    console.print("over context limit: " + "  ".join(f"{k} {v:.1%}" for k, v in p.over_limit.items()))
    console.print("languages: " + ", ".join(f"{k} {v:.0%}" for k, v in p.languages.items()))
    console.print(f"recommended: language: [green]{p.recommended_language}[/]  long_text: "
                  f"[green]{p.recommended_long_text}[/]")
    for n in p.notes:
        console.print(f"[yellow]note:[/] {escape(n)}")
    show = min(10, len(p.sample))
    if show:
        import pandas as pd

        console.print(_df_table(pd.DataFrame(p.sample[:show]), title=f"sample ({show} of {len(p.sample)}; "
                                "--json for all)", max_text=100))


@app.command(rich_help_panel=STEPS)
@_handle_errors
def frame(use_case: Annotated[str, typer.Option("--use-case", "-u", help="feedback | reviews | custom")] = "custom",
          data: Annotated[Path | None, typer.Option("--data", help="Data file to profile and sample.")] = None,
          text_col: TextCol = None, id_col: IdCol = None, context_col: CtxCols = None, sheet: Sheet = None,
          describe: Annotated[str, typer.Option("--describe", "-d",
                                                help="Your use case in a sentence or two.")] = "",
          out: Annotated[Path, typer.Option("--out", "-o", help="Spec file to write.")] = Path("spec.yaml"),
          prompt_out: Annotated[Path, typer.Option("--prompt-out", help="Framing prompt for an LLM.")]
          = Path("frame_prompt.md"),
          overwrite: Annotated[bool, typer.Option("--overwrite", help="Replace an existing spec file.")] = False,
          ) -> None:
    """Write a starter spec from a template plus frame_prompt.md for an LLM to improve it."""
    from lattice.data import profile as do_profile
    from lattice.frame import frame_prompt, template_spec

    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite or choose --out")
    spec = template_spec(use_case)
    prof = None
    if data is not None:
        ds = _load_ds(data, text_col, id_col, context_col, sheet)
        prof = do_profile(ds)
        upd: dict[str, Any] = {"language": "auto" if prof.recommended_language == "multilingual" else "en",
                               "long_text": prof.recommended_long_text}
        if context_col:
            upd["context_fields"] = list(context_col)
        spec = spec.model_copy(update=upd)
    spec.save(out)
    prompt_out.write_text(frame_prompt(describe, spec, prof, template=use_case), encoding="utf-8")
    issues = spec.lint(sample_texts=[r["text"] for r in prof.sample] if prof else None)
    console.print(f"wrote [bold]{out}[/] ({len(spec.attributes)} attributes from the '{use_case}' template) "
                  f"and [bold]{prompt_out}[/]")
    for i in issues:
        if i.level != "info" or i.code == "L111":
            console.print(f"  {escape(str(i))}")
    console.print("next: edit the spec (or give frame_prompt.md to an LLM such as Claude), then "
                  f"[cyan]lattice validate {out}[/]")


@app.command(rich_help_panel=STEPS)
@_handle_errors
def validate(spec: OptSpec = None,
             data: Annotated[Path | None, typer.Option("--data", help="Check questions are grounded in this data.")]
             = None,
             text_col: TextCol = None, sheet: Sheet = None,
             rows: Annotated[int | None, typer.Option("--rows", help="Rows to estimate runtime for.")] = None,
             show_info: Annotated[bool, typer.Option("--all", help="Also show info-level advice.")] = False,
             as_json: JsonOpt = False) -> None:
    """Lint a spec against the question-framing rules and estimate runtime. Exit 1 on errors."""
    from lattice.data import profile as do_profile
    from lattice.lint import estimate_runtime
    from lattice.spec import Spec

    s = Spec.load(_spec_arg(spec))
    sample = None
    n_rows = rows
    proj = _project()
    if data is None and spec is None and proj is not None and proj.data_path.is_file():
        data = proj.data_path
    if data is not None:
        ds = _load_ds(data, text_col, None, None, sheet)
        sample = [r["text"] for r in do_profile(ds, sample_n=200).sample]
        n_rows = n_rows or len(ds)
    issues = s.lint(sample_texts=sample)
    est = estimate_runtime(s, n_rows or 5000)
    errors = [i for i in issues if i.level == "error"]
    if as_json:
        _print_json({"spec": s.spec, "hash": s.hash(), "attributes": len(s.attributes),
                     "issues": [i.to_dict() for i in issues], "estimate": {"rows": n_rows or 5000, **est},
                     "ok": not errors})
    else:
        shown = [i for i in issues if show_info or i.level != "info"]
        for i in shown:
            color = {"error": "red", "warning": "yellow", "info": "blue"}[i.level]
            console.print(f"[{color}]{escape(str(i))}[/]")
        hidden = len(issues) - len(shown)
        n_w = sum(i.level == "warning" for i in issues)
        console.print(f"[bold]{s.spec}[/] ({s.hash()}): {len(s.attributes)} attributes, {len(s.derived)} derived · "
                      f"{len(errors)} error(s), {n_w} warning(s)" + (f", {hidden} info (--all)" if hidden else ""))
        r = n_rows or 5000
        console.print(f"estimated runtime for {r} rows: CPU ~{est['cpu_low_s'] / 60:.0f}-{est['cpu_high_s'] / 60:.0f} "
                      f"min · GPU ~{est['gpu_low_s'] / 60:.1f}-{est['gpu_high_s'] / 60:.1f} min · real time "
                      f"~{est['realtime_cpu_s']} s/text on CPU")
    if errors:
        raise typer.Exit(1)


@app.command(rich_help_panel=STEPS)
@_handle_errors
def preview(file: OptFile = None, spec: OptSpec = None, n: Annotated[int, typer.Option("-n", help="Rows to tag.")] = 20,
            seed: Annotated[int | None, typer.Option(help="Random rows with this seed (default: first n).")] = None,
            calibration: Annotated[Path | None, typer.Option("--calibration")] = None,
            text_col: TextCol = None, id_col: IdCol = None, context_col: CtxCols = None, sheet: Sheet = None,
            backend: BackendOpt = None, device: DeviceOpt = None, as_json: JsonOpt = False) -> None:
    """Tag a few rows and show the answers: a fast sanity check of the spec."""
    ds = _load_ds(file, text_col, id_col, context_col, sheet)
    spec = _spec_arg(spec)
    tagger = _tagger(spec, backend, device, calibration or _default_calibration(spec))
    df = tagger.preview(ds, n=n, seed=seed)
    if as_json:
        _print_json(df.to_dict(orient="records"))
        return
    console.print(_answers_table(df, tagger.spec, title=f"preview: {len(df)} rows"))
    console.print("yes/no attributes are listed under the answer they got; choice and scale show their value. "
                  "--json for probabilities.")


@app.command("teacher-sample", rich_help_panel=STEPS)
@_handle_errors
def teacher_sample_cmd(file: OptFile = None, spec: OptSpec = None, n: Annotated[int, typer.Option("-n", help="Rows to label.")] = 100,
                       out_dir: Annotated[Path, typer.Option("--out-dir", "-o")] = Path("."),
                       pre_tag: Annotated[bool, typer.Option(
                           "--pre-tag", help="Pre-tag a pool with the model to oversample rare 'yes' answers.")]
                       = False,
                       exclude: Annotated[list[Path] | None, typer.Option(
                           "--exclude", help="Leave out the rows in this file (labels JSONL, or a CSV/XLSX with "
                           "an id column, e.g. an earlier teacher_sample.csv) and any row with the same text. "
                           "Use it to draw training rows for fine-tuning. Repeatable.")] = None,
                       pool: Annotated[int, typer.Option(help="Rows pre-tagged by --pre-tag.")] = 2000,
                       rare_share: Annotated[float, typer.Option(
                           help="With --pre-tag: per yes/no question, up to this share of -n is filled with rows "
                           "the model thinks are 'yes'.")] = 0.1,
                       seed: int = 0, text_col: TextCol = None, id_col: IdCol = None, context_col: CtxCols = None,
                       sheet: Sheet = None, backend: BackendOpt = None, device: DeviceOpt = None) -> None:
    """Export a stratified sample to label (CSV for people, label_prompt.md for an LLM)."""
    from lattice.calibrate import label_template_rows, read_ids, teacher_sample
    from lattice.data import DataError
    from lattice.frame import label_prompt
    from lattice.spec import Spec

    ds = _load_ds(file, text_col, id_col, context_col, sheet)
    file, spec = ds.path, _spec_arg(spec)
    s = Spec.load(spec)
    excluded = {i for p in (exclude or []) for i in read_ids(p)}
    unknown = excluded - set(ds.ids)
    if excluded and len(unknown) == len(excluded):
        raise DataError(f"none of the {len(excluded)} --exclude ids are in {file}; check --id-col")
    tagger = _tagger(spec, backend, device) if pre_tag else None
    sample = teacher_sample(ds, s, n=n, seed=seed, tagger=tagger, pool=pool, rare_share=rare_share,
                            exclude_ids=excluded, distinct=bool(excluded))
    if excluded:
        console.print(f"left out {len(excluded) - len(unknown)} excluded rows and every row sharing their text; "
                      "one row per distinct text")
    fields = [f for f in (s.context_fields or ds.context_cols) if f in ds.df.columns]
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_df = label_template_rows(sample, s, fields)
    csv_path, prompt_path = out_dir / "teacher_sample.csv", out_dir / "label_prompt.md"
    sheet_df.to_csv(csv_path, index=False)
    rows = sheet_df[["id", "text", *fields]].to_dict(orient="records")
    prompt_path.write_text(label_prompt(s, rows), encoding="utf-8")
    console.print(f"wrote [bold]{csv_path}[/] ({len(sheet_df)} rows) and [bold]{prompt_path}[/]")
    name = "train_labels.jsonl" if excluded else "teacher_labels.jsonl"
    console.print("label them either way:\n"
                  "  · by hand: fill one column per attribute in the CSV, then pass the CSV as --labels\n"
                  f"  · with an LLM: give it label_prompt.md, save its answer as {name}")
    if excluded:
        first = (exclude or [None])[0]
        held = f"--holdout-from {first}" if first and first.suffix == ".jsonl" else \
            "--holdout-from <the graded set's labels>"
        console.print(f"then: [cyan]lattice finetune-export {file} {spec} --labels {name} {held}[/]")
    else:
        console.print(f"then: [cyan]lattice calibrate {file} {spec} --labels {name}[/]")


@app.command(rich_help_panel=STEPS)
@_handle_errors
def calibrate(file: OptFile = None, spec: OptSpec = None,
              labels: Annotated[Path | None, typer.Option(
                  "--labels", "-l", help="teacher_labels.jsonl or a filled CSV. Default: the project's graded "
                  "labels (labels/graded_labels.jsonl or a filled labels/graded_sample.csv).")] = None,
              out: Annotated[Path | None, typer.Option(
                  "--out", "-o", help="Default: calibration.json, or <spec>.calibration.json in a project.")]
              = None,
              disagreements: Annotated[Path | None, typer.Option(help="CSV of teacher-model disagreements.")]
              = None,
              target_accuracy: Annotated[float, typer.Option(help="Accepted accuracy for 'trusted'.")] = 0.90,
              target_coverage: Annotated[float, typer.Option(help="Coverage for 'trusted'.")] = 0.60,
              weak_accuracy: Annotated[float, typer.Option(help="Accepted accuracy for 'weak'.")] = 0.80,
              target_balanced: Annotated[float, typer.Option(
                  help="Balanced accuracy for 'trusted' (0.5 = a question that always gives the same answer).")]
              = 0.75,
              text_col: TextCol = None, id_col: IdCol = None, context_col: CtxCols = None, sheet: Sheet = None,
              backend: BackendOpt = None, device: DeviceOpt = None, as_json: JsonOpt = False) -> None:
    """Measure the model against teacher labels per question; write calibration.json."""
    from lattice.calibrate import Targets
    from lattice.calibrate import calibrate as do_calibrate

    ds = _load_ds(file, text_col, id_col, context_col, sheet)
    spec_given = spec is not None
    spec = _spec_arg(spec)
    proj = _project()
    if labels is None:
        labels = proj.labels_file() if proj is not None else None
        if labels is None:
            raise FileNotFoundError("no labels given (--labels), and the project has none yet: run "
                                    "`lattice label` and label the rows it picks"
                                    if proj is not None else "no labels given; pass --labels")
    in_project = proj is not None and not spec_given or (proj is not None and _same_file(spec, proj.spec_path))
    if out is None:
        out = proj.calibration_path(spec) if in_project else Path("calibration.json")
    if disagreements is None:
        disagreements = proj.disagreements_path(spec) if in_project else Path("disagreements.csv")
    tagger = _tagger(spec, backend, device)
    targets = Targets(trusted_accuracy=target_accuracy, trusted_coverage=target_coverage,
                      weak_accuracy=weak_accuracy, trusted_balanced=target_balanced)
    rep = do_calibrate(tagger, ds, labels, out=out, targets=targets, disagreements_out=disagreements)
    table = rep.table()
    if as_json:
        _print_json({"calibration": str(out), "report": table.to_dict(orient="records"), "warnings": rep.warnings})
        return
    _print_calibration(rep, table, out, disagreements)


def _print_calibration(rep, table, out: Path, disagreements: Path | None, hint: bool = True) -> None:
    t = Table(title=f"calibration vs {rep.calibration.n_labels} teacher labels",
              caption="acc = raw accuracy · ECE before→after temperature T · τ = confidence threshold · "
                      "cov = share auto-accepted · acc@τ = accuracy on accepted rows · bal = balanced accuracy "
                      "(finds each answer, not just the common one)")
    t.add_column("attribute", no_wrap=True)
    t.add_column("status", no_wrap=True)
    for c in ("n", "acc", "F1", "ECE", "T", "τ", "cov", "acc@τ", "bal"):
        t.add_column(c, justify="right", no_wrap=True)
    colors = {"trusted": "green", "weak": "yellow", "failing": "red", "uncalibrated": "dim"}

    def f(v, fmt="{:.2f}"):
        return "" if v is None or v != v else fmt.format(v)

    for _, r in table.iterrows():
        t.add_row(r["attribute"], f"[{colors[r['status']]}]{r['status']}[/]", f(r["n"], "{:.0f}"),
                  f(r["accuracy"]), f(r["macro_f1"]), f"{f(r['ece_before'])}→{f(r['ece_after'])}",
                  f(r["temperature"]), f(r["threshold"]), f(r["coverage"], "{:.0%}"),
                  f(r["accepted_accuracy"], "{:.0%}"), f(r["balanced_accuracy"]))
    console.print(t)
    for w in rep.warnings:
        console.print(f"[yellow]warning:[/] {escape(w)}")
    n_fail = int((table["status"] == "failing").sum())
    console.print(f"wrote [bold]{out}[/]" + (f" and [bold]{disagreements}[/] ({len(rep.disagreements)} rows)"
                                             if disagreements else ""))
    if n_fail and hint:
        console.print(f"[red]{n_fail} failing question(s)[/]: rephrase and recalibrate, drop them, or fine-tune "
                      "(lattice improve). `lattice run` refuses them unless --force.")


@app.command(rich_help_panel=EVERYDAY)
@_handle_errors
def run(file: OptFile = None, spec: OptSpec = None,
        calibration: Annotated[Path | None, typer.Option(
            "--calibration", help="Default: the project's calibration for this spec, if any.")] = None,
        out: Annotated[Path | None, typer.Option(
            "--out", "-o", help="Default: <input>_tagged.<ext> (in results/ in a project)")] = None,
        out_format: Annotated[str | None, typer.Option("--format", help="csv | tsv | xlsx | jsonl | parquet")]
        = None,
        checkpoint_every: Annotated[int, typer.Option(help="Rows per checkpoint.")] = 500,
        restart: Annotated[bool, typer.Option("--restart", help="Discard an existing checkpoint.")] = False,
        force: Annotated[bool, typer.Option("--force", help="Run questions that failed calibration.")] = False,
        allow_mismatch: Annotated[bool, typer.Option(help="Use a calibration fitted for another spec version.")]
        = False,
        keep_checkpoints: bool = False,
        no_progress: Annotated[bool, typer.Option("--no-progress")] = False,
        text_col: TextCol = None, id_col: IdCol = None, context_col: CtxCols = None, sheet: Sheet = None,
        backend: BackendOpt = None, device: DeviceOpt = None, as_json: JsonOpt = False) -> None:
    """Tag every row and write the enriched table (resumable: rerun after an interruption)."""
    from lattice.output import default_output_path
    from lattice.runner import run as do_run

    ds = _load_ds(file, text_col, id_col, context_col, sheet)
    spec = _spec_arg(spec)
    proj = _project()
    if out is None:
        out = (proj.output_path(out_format) if proj is not None and _same_file(ds.path, proj.data_path)
               else default_output_path(ds.path, out_format))
        out.parent.mkdir(parents=True, exist_ok=True)
    if calibration is None:
        calibration = _default_calibration(spec, strict=not allow_mismatch)
        if calibration is None and proj is not None and not as_json:
            console.print("[yellow]note:[/] no calibration for this spec yet, so every answer uses the spec's "
                          "review_threshold; run [cyan]lattice check[/] first to measure the questions.")
    tagger = _tagger(spec, backend, device, calibration, allow_mismatch)
    res = do_run(tagger, ds, out, checkpoint_every=checkpoint_every, resume=not restart, force=force,
                 out_format=out_format, progress=not (no_progress or as_json),
                 keep_checkpoints=keep_checkpoints)
    if as_json:
        _print_json(res.__dict__)
        return
    for w in res.warnings:
        console.print(f"[yellow]warning:[/] {escape(w)}")
    shown = proj.rel(res.output) if proj is not None else res.output
    msg = f"wrote [bold]{shown}[/]: {res.rows} rows"
    if res.resumed:
        msg += f" ({res.resumed} resumed from checkpoint)"
    console.print(msg + f", {res.needs_review} need review · manifest "
                  f"{proj.rel(res.manifest) if proj is not None else res.manifest}")
    in_project = proj is not None and _same_file(Path(res.output).parent, proj.results_dir)
    console.print("next: [cyan]lattice results[/]" if in_project else f"next: [cyan]lattice summary {res.output}[/]")


@app.command(rich_help_panel=STEPS)
@_handle_errors
def summary(output: Annotated[Path | None, typer.Argument(
                help="A tagged file. Default: the project's latest run.", show_default=False)] = None,
            as_json: JsonOpt = False,
            top: Annotated[int, typer.Option(help="Co-occurring pairs to show.")] = 10) -> None:
    """Per-attribute distribution, unsure and review rates, top co-occurrences."""
    from lattice.output import read_output
    from lattice.output import summary as do_summary

    output = output or _latest_output()
    s = do_summary(read_output(output), top_pairs=top)
    if as_json:
        _print_json(s)
        return
    nr = s.get("needs_review")
    console.print(f"[bold]{output}[/]: {s['rows']} rows" +
                  (f" · needs review {nr['count']} ({nr['share']:.1%})" if nr else ""))
    t = Table(title="attributes")
    t.add_column("attribute")
    t.add_column("distribution")
    t.add_column("unsure")
    t.add_column("mean p")
    for k, v in s["attributes"].items():
        dist = "  ".join(f"{val} {c} ({v['shares'][val]:.0%})" for val, c in v["counts"].items())
        t.add_row(k, dist, f"{v['unsure_rate']:.1%}", f"{v['mean_p']:.2f}" if "mean_p" in v else "")
    console.print(t)
    if s["co_occurrence"]:
        t2 = Table(title="top co-occurrences (both yes)")
        for c in ("a", "b", "both_yes", "share", "lift"):
            t2.add_column(c)
        for p in s["co_occurrence"]:
            t2.add_row(p["a"], p["b"], str(p["both_yes"]), f"{p['share']:.1%}", str(p["lift"]))
        console.print(t2)


@app.command("filter", rich_help_panel=STEPS)
@_handle_errors
def filter_cmd(output: Path, expression: str,
               limit: Annotated[int, typer.Option(help="Matching rows to show.")] = 10,
               out: Annotated[Path | None, typer.Option("--out", "-o", help="Write all matching rows here.")]
               = None,
               text_col: TextCol = None, as_json: JsonOpt = False) -> None:
    """Count and show rows matching an expression, e.g. "sizing_issue == 'yes' and rating >= 4"."""
    from lattice.data import _guess_text_col
    from lattice.output import filter_rows, read_output, write_table

    df = read_output(output)
    m = filter_rows(df, expression)
    if out is not None:
        write_table(m, out)
    tcol = text_col
    if tcol is None:
        try:
            tcol = _guess_text_col(df)
        except Exception:
            tcol = None
    if as_json:
        cols = [c for c in df.columns if not c.startswith("attr_")]
        _print_json({"expression": expression, "count": len(m), "total": len(df),
                     "rows": m[cols].head(limit).to_dict(orient="records")})
        return
    console.print(f"[bold]{len(m)}[/] of {len(df)} rows match [cyan]{escape(expression)}[/]")
    if len(m) and limit:
        show = [c for c in df.columns if not c.startswith("attr_") and c not in ("review_reasons",)]
        if tcol in show:
            show = [c for c in show if c != tcol][:3] + [tcol]
        view = m[show].head(limit).rename(columns={tcol: "text"} if tcol else {})
        console.print(_df_table(view, max_text=90))
    if out is not None:
        console.print(f"wrote {len(m)} rows to [bold]{out}[/]")


@app.command(rich_help_panel=STEPS)
@_handle_errors
def warmup(spec: Annotated[Path | None, typer.Argument(help="Spec whose checkpoint to load.")] = None,
           language: Annotated[str, typer.Option(help="en | multilingual | auto")] = "en",
           device: DeviceOpt = None) -> None:
    """Download and load the Laya checkpoint ahead of time (about 650-810 MB, once)."""
    from lattice.backends.laya import LayaBackend
    from lattice.spec import Spec

    proj = _project()
    if spec is None and proj is not None and proj.spec_path.is_file():
        spec = proj.spec_path
    if spec is not None:
        s = Spec.load(spec)
        b = LayaBackend(checkpoint=s.backend.checkpoint, revision=s.backend.revision, device=device or s.backend.device)
        language = s.language
    else:
        b = LayaBackend(device=device)
    with console.status("downloading / loading Laya…"):
        b.warmup(language)
    console.print(f"ready: {b.info()}")


@app.command("finetune-export", rich_help_panel=STEPS)
@_handle_errors
def finetune_export(file: Path, spec: Path,
                    labels: Annotated[Path, typer.Option("--labels", "-l")],
                    holdout: Annotated[float, typer.Option(help="Share of labelled rows kept for recalibration.")]
                    = 0.3,
                    holdout_from: Annotated[Path | None, typer.Option(
                        "--holdout-from", help="Use exactly the ids in this labels file as the holdout "
                        "(e.g. the teacher sample the base model was calibrated on). Overrides --holdout.")] = None,
                    out_dir: Annotated[Path, typer.Option("--out-dir", "-o")] = Path("."),
                    seed: int = 0, text_col: TextCol = None, id_col: IdCol = None, context_col: CtxCols = None,
                    sheet: Sheet = None) -> None:
    """Export teacher labels in Laya's training format, keeping a holdout for recalibration."""
    from lattice.finetune import export_finetune
    from lattice.spec import Spec

    ds = _load_ds(file, text_col, id_col, context_col, sheet)
    res = export_finetune(Spec.load(spec), ds, labels, out_dir, holdout=holdout, seed=seed,
                          holdout_from=holdout_from)
    console.print(f"wrote [bold]{res['train']}[/] ({res['train_rows']} rows), [bold]{res['eval']}[/] and "
                  f"[bold]{res['holdout']}[/] ({res['holdout_rows']} rows)")
    for w in res["warnings"]:
        console.print(f"[yellow]warning:[/] {escape(w)}")
    console.print(f"next (on a GPU): [cyan]lattice finetune {spec} --train {res['train']} --eval {res['eval']} "
                  "--out ./ft-checkpoint[/]")


@app.command(rich_help_panel=STEPS)
@_handle_errors
def finetune(spec: Path, train: Annotated[Path, typer.Option("--train", help="finetune_train.jsonl")],
             out: Annotated[Path, typer.Option("--out", "-o", help="Directory for the new checkpoint.")],
             eval_file: Annotated[Path | None, typer.Option(
                 "--eval", help="finetune_eval.jsonl: report before/after on rows never trained on.")] = None,
             epochs: int = 4, base: Annotated[str | None, typer.Option(help="Base checkpoint (Hub id or dir).")]
             = None, device: DeviceOpt = None,
             micro_batch: Annotated[int, typer.Option(help="Rows per forward pass; lower it on out-of-memory.")]
             = 8,
             grad_accum: Annotated[int, typer.Option(help="Micro-batches per optimizer update.")] = 8,
             encoder_lr: float = 2.5e-5,
             checkpoint_ref: Annotated[str | None, typer.Option(
                 "--checkpoint-ref", help="What the new spec's backend.checkpoint should say, e.g. a Hub id "
                 "you will upload to. Default: --out as a path relative to the spec's folder (./ or ../), so "
                 "the spec, its calibration and the checkpoint can move together.")]
             = None,
             keep_latest: Annotated[bool, typer.Option(help="Keep Laya's per-epoch checkpoint_latest/ copy.")]
             = False) -> None:
    """Fine-tune Laya on the exported labels and write <spec>-ft.yaml pointing at the new checkpoint."""
    from lattice.finetune import eval_table, spec_with_checkpoint
    from lattice.finetune import finetune as do_finetune
    from lattice.spec import Spec

    s = Spec.load(spec)
    summary_ = do_finetune(s, train, out, base=base, epochs=epochs, device=device or "auto", eval_jsonl=eval_file,
                           keep_latest=keep_latest, micro_batch=micro_batch, grad_accum=grad_accum,
                           encoder_lr=encoder_lr)
    new_path = spec.with_name(spec.stem + "-ft" + spec.suffix)
    if checkpoint_ref is None:
        rel = Path(os.path.relpath(out.resolve(), new_path.resolve().parent)).as_posix()
        checkpoint_ref = rel if rel.startswith("../") else "./" + rel
    new = spec_with_checkpoint(s, checkpoint_ref)
    new.save(new_path)
    (out / "lattice_finetune_summary.json").write_text(json.dumps(summary_, indent=2, default=str), encoding="utf-8")
    rows = eval_table(summary_)
    if rows:
        rep = summary_.get("train_report") or {}
        t = Table(title=f"laya.train: {rep.get('eval_items', '?')} items, {rep.get('eval_mode', '')}")
        for c in ("metric", "before", "after"):
            t.add_column(c, justify="right" if c != "metric" else "left")
        for m, b, a in rows:
            t.add_row(m, "-" if b is None else f"{b:.3f}", "-" if a is None else f"{a:.3f}")
        console.print(t)
    console.print(f"checkpoint: [bold]{out}[/] · spec: [bold]{new_path}[/] (backend.checkpoint: "
                  f"{escape(new.backend.checkpoint or '')})")
    console.print(f"next: recalibrate on the holdout: [cyan]lattice calibrate <data> {new_path} "
                  "--labels holdout_labels.jsonl[/]")


# ---- everyday commands (project-based) ---------------------------------------------------------
STATE_MARK = {"done": "[green]✓[/]", "todo": "[red]✗[/]", "warn": "[yellow]![/]", "optional": "[blue]+[/]"}


@app.command(rich_help_panel=EVERYDAY)
@_handle_errors
def init(file: Annotated[Path | None, typer.Argument(
             help="Your data file (CSV, TSV, XLSX, JSONL, TXT or Parquet). Leave out to change an existing "
             "project's settings.", show_default=False)] = None,
         template: Annotated[str | None, typer.Option(
             "--template", help="Starter questions: reviews | feedback | custom.")] = None,
         text_col: TextCol = None, id_col: IdCol = None, context_col: CtxCols = None, sheet: Sheet = None,
         spec: Annotated[Path | None, typer.Option(
             "--spec", help="Spec file the project uses (default spec.yaml). Point it at another spec to switch.")]
         = None,
         describe: Annotated[str, typer.Option(
             "--describe", "-d", help="Your use case in a sentence or two, for frame_prompt.md.")] = "",
         backend: BackendOpt = None, device: DeviceOpt = None) -> None:
    """Start a project in this folder: remembers your file, its columns and your questions."""
    from lattice.data import FORMATS, read_table
    from lattice.data import profile as do_profile
    from lattice.frame import frame_prompt, template_spec
    from lattice.project import PROJECT_FILE, guess_columns

    root = Path.cwd()
    existing = Project.load(root / PROJECT_FILE) if (root / PROJECT_FILE).is_file() else None
    if existing is None and file is None:
        raise ProjectError("no project here yet: give your data file, e.g. `lattice init reviews.csv`")
    proj = existing or Project.create(root, data="")
    guess: dict[str, Any] | None = None
    if file is not None:
        if not file.is_file():
            raise FileNotFoundError(f"data file not found: {file}")
        fmt = FORMATS.get(file.suffix.lower())
        if fmt is None:
            raise ValueError(f"unsupported file type {file.suffix!r}; use one of {sorted(set(FORMATS))}")
        try:
            data_rel = Path(os.path.relpath(file.resolve(), root)).as_posix()
        except ValueError:
            data_rel = str(file.resolve())
        changed_file = data_rel != proj.data
        proj.data = data_rel
        if changed_file:  # new file: its columns may differ
            proj.text_col = proj.id_col = proj.sheet = None
            proj.context_cols = []
        df = read_table(file, fmt, sheet=sheet or proj.sheet)
        guess = guess_columns(df) if fmt != "txt" else {"text_col": "text", "text_sure": True, "id_col": None,
                                                         "others": [], "text_reason": "a text file"}
        if not changed_file:
            guess = None
        elif guess is not None:
            proj.text_col = proj.text_col or guess["text_col"]
            proj.id_col = proj.id_col or guess["id_col"]
    for k, v in (("text_col", text_col), ("id_col", id_col), ("sheet", sheet), ("backend", backend),
                 ("device", device)):
        if v is not None:
            setattr(proj, k, v or None)
    if context_col:
        proj.context_cols = list(context_col)
    if spec is not None:
        proj.spec = Path(os.path.relpath(spec.resolve(), root)).as_posix()
    ds = proj.dataset()  # validates columns before anything is written
    wrote_spec = False
    if not proj.spec_path.exists():
        s = template_spec(template or "custom")
        prof = do_profile(ds)
        upd: dict[str, Any] = {"language": "auto" if prof.recommended_language == "multilingual" else "en",
                               "long_text": prof.recommended_long_text}
        if proj.context_cols:
            upd["context_fields"] = list(proj.context_cols)
        s = s.model_copy(update=upd)
        s.save(proj.spec_path)
        (root / "frame_prompt.md").write_text(frame_prompt(describe, s, prof, template=template or "custom"),
                                              encoding="utf-8")
        wrote_spec = True
    elif template is not None:
        err.print(f"[yellow]note:[/] {proj.spec} already exists, so --template was not applied (delete it or "
                  "pass --spec new.yaml to start from a template)")
    elif proj.context_cols and spec is None:
        from lattice.spec import Spec

        s = Spec.load(proj.spec_path)
        if list(s.context_fields) != list(proj.context_cols):
            s.model_copy(update={"context_fields": list(proj.context_cols)}).save(proj.spec_path)
            console.print(f"updated context_fields in {proj.spec} (recalibrate with [cyan]lattice check[/])")
    proj.save()
    console.print(f"{'updated' if existing else 'created'} [bold]{PROJECT_FILE}[/]")
    note = ""
    if guess is not None and text_col is None:
        note = f" (guessed from {guess['text_reason']})"
    console.print(f"  data: [bold]{proj.data}[/] · {len(ds):,} rows · text column [cyan]{ds.text_col}[/]{note}"
                  + (f" · id column [cyan]{ds.id_col}[/]" if ds.id_col else " · ids: row numbers"))
    if guess is not None and not guess["text_sure"] and text_col is None:
        console.print(f"  [yellow]check:[/] not sure '{ds.text_col}' is the text; if not, run "
                      "[cyan]lattice init --text-col <column>[/]")
    others = [c for c in (guess or {}).get("others", []) if c not in proj.context_cols]
    if others:
        shown = ", ".join(others[:8]) + (" …" if len(others) > 8 else "")
        low = {c.lower(): c for c in others}
        pick = next((low[k] for k in ("rating", "stars", "score", "category", "product", "product_name", "plan",
                                      "channel") if k in low), others[0])
        console.print(f"  other columns: {shown}. To show one to the model as context, run "
                      f"[cyan]lattice init -c {pick}[/]")
    if proj.context_cols:
        console.print(f"  shown to the model: {', '.join(proj.context_cols)}")
    if wrote_spec:
        console.print(f"  questions: [bold]{proj.spec}[/] from the '{template or 'custom'}' template, and "
                      "[bold]frame_prompt.md[/] to improve them with an AI chatbot")
        if template is None:
            console.print("  [dim]tip: --template reviews or --template feedback gives ready-made questions[/]")
        console.print(f"next: edit the questions in [bold]{proj.spec}[/], then run [cyan]lattice label --auto[/] "
                      "(Claude labels the exam rows; drop --auto to label by hand)")
    else:
        console.print(f"  questions: [bold]{proj.spec}[/]")
        console.print("next: [cyan]lattice status[/]")


@app.command(rich_help_panel=EVERYDAY)
@_handle_errors
def status(as_json: JsonOpt = False) -> None:
    """Where the project stands and the exact command to run next."""
    from lattice.workflow import project_status

    proj = _project(required=True)
    st = project_status(proj)
    if as_json:
        nxt = st.next
        _print_json({"project": str(proj.path), "steps": [s.__dict__ for s in st.steps],
                     "next": nxt.next_cmd if nxt else None})
        return
    console.print(f"[bold]project[/] {proj.rel(proj.path)}")
    for s in st.steps:
        console.print(f"  {STATE_MARK[s.state]} {s.name:<10} {escape(s.detail)}")
    nxt = st.next
    if nxt is not None:
        console.print(f"next: [cyan]{escape(nxt.next_cmd)}[/]")
    else:
        opt = [s for s in st.steps if s.state == "optional"]
        console.print("all steps done: [cyan]lattice results[/] to explore the answers"
                      + (f"; optional: [cyan]{opt[0].next_cmd}[/]" if opt else ""))


@app.command(rich_help_panel=EVERYDAY)
@_handle_errors
def label(n: Annotated[int | None, typer.Option(
              "-n", help="Rows to pick (default 120 for the test set, 300 with --training).")] = None,
          training: Annotated[bool, typer.Option(
              "--training", help="Pick rows to train on for `lattice improve` (never the test-set rows).")]
          = False,
          auto: Annotated[bool, typer.Option(
              "--auto", help="Label the rows automatically with Claude (sends them to Anthropic's API; "
              "needs `ant auth login` or ANTHROPIC_API_KEY).")] = False,
          model: ModelOpt = None,
          redo: Annotated[bool, typer.Option("--redo", help="Pick a new sample even if one exists.")] = False,
          pre_tag: Annotated[bool, typer.Option(
              "--pre-tag", help="Let the model pre-tag a pool first, to include more rows with rare 'yes' "
              "answers (slower on CPU).")] = False,
          seed: int = 0, backend: BackendOpt = None, device: DeviceOpt = None) -> None:
    """Pick rows to label, and label them automatically with Claude (--auto) or say how to label them."""
    from lattice.workflow import (
        count_labels,
        draw_sample,
        label_instructions,
        sample_label_status,
        sample_rows,
    )

    proj = _project(required=True)
    spec_path = proj.base_spec_path if training else proj.spec_path
    if not spec_path.is_file():
        raise FileNotFoundError(f"{proj.rel(spec_path)} does not exist; run `lattice init --template ...`")
    what = "training" if training else "test (graded)"
    sample = proj.sample_path(training)
    if redo:
        _set_aside_labels(proj, training)
    labels = proj.labels_file(training)
    ids, done = sample_label_status(proj, training)
    unfinished = auto and sample.is_file() and bool(set(ids) - done)  # resume an interrupted --auto run
    if labels is not None and not redo and not unfinished:
        from lattice.spec import Spec

        k = count_labels(labels, Spec.load(spec_path))
        console.print(f"the {what} set is labelled: {k} rows in [bold]{proj.rel(labels)}[/]")
        console.print(f"next: [cyan]{'lattice improve' if training else 'lattice check'}[/] "
                      "(or --redo to pick new rows)")
        return
    if sample.is_file() and not redo:
        console.print(f"the {what} sample is waiting to be labelled ({sample_rows(sample)} rows).")
    else:
        tagger = _tagger(spec_path, backend, device) if pre_tag else None
        with console.status("picking rows…"):
            want = n or (300 if training else 120)
            csv_path, prompt_path, k = draw_sample(proj, spec_path, want, training, seed=seed, tagger=tagger)
        console.print(f"picked {k} rows for the {what} set" + (" (all the distinct rows left)" if k < want else "") +
                      (", none of them in the test set" if training else
                       ": this is the exam the model is graded on, so it is never used for training"))
    if auto:
        _auto_label(proj, spec_path, training, model)
        console.print(f"next: [cyan]{'lattice improve' if training else 'lattice check'}[/]")
        return
    for line in label_instructions(proj, training):
        console.print(line)


def _set_aside_labels(proj: Project, training: bool) -> None:
    """--redo: keep old labels as *.old.jsonl so they are not mixed with a new sample."""
    j = proj.labels_jsonl_path(training)
    if j.is_file():
        old = j.with_suffix(".old.jsonl")
        j.replace(old)
        console.print(f"moved the old labels to {proj.rel(old)}")


def _auto_label(proj: Project, spec_path: Path, training: bool, model: str | None) -> None:
    from lattice.autolabel import DEFAULT_MODEL
    from lattice.workflow import auto_label_sample, sample_label_status

    ids, done = sample_label_status(proj, training)
    left = len(set(ids) - done)
    m = model or DEFAULT_MODEL
    if done:
        console.print(f"{len(done)} rows already labelled; labelling the other {left}")
    console.print(f"sending {left} rows to Anthropic ({m}) to label them…")
    with console.status(f"labelling {left} rows with Claude…"):
        res = auto_label_sample(proj, spec_path, training, model=m)
    jsonl = proj.rel(proj.labels_jsonl_path(training))
    cost = res.usage.cost(res.model)
    console.print(f"labelled {res.labelled} rows into [bold]{jsonl}[/] · {res.usage.requests} requests, "
                  f"{res.usage.input_tokens + res.usage.cache_read_tokens + res.usage.cache_write_tokens:,} "
                  f"input / {res.usage.output_tokens:,} output tokens" +
                  (f" · about ${cost:.2f}" if cost is not None else ""))
    noisy = {k: v for k, v in res.unsure.items() if v}
    if noisy:
        console.print("answered unsure (skipped when measuring): " +
                      ", ".join(f"{k} {v}" for k, v in noisy.items()))
    if res.missing:
        console.print(f"[yellow]warning:[/] {len(res.missing)} rows got no labels; run the same command again "
                      "to retry them")
    console.print(f"[dim]These labels come from {res.model}, not a person: spot-check a few rows in {jsonl}.[/]")


@app.command(rich_help_panel=EVERYDAY)
@_handle_errors
def check(n: Annotated[int, typer.Option("-n", help="Rows to preview first (0 to skip).")] = 5,
          backend: BackendOpt = None, device: DeviceOpt = None, as_json: JsonOpt = False) -> None:
    """Lint the questions, preview a few rows, and measure each question against your labels."""
    from lattice.calibrate import calibrate as do_calibrate
    from lattice.spec import Spec

    proj = _project(required=True)
    spec_path = _spec_arg(None)
    s = Spec.load(spec_path)
    issues = [i for i in s.lint() if i.level != "info"]
    errors = [i for i in issues if i.level == "error"]
    if not as_json:
        for i in issues:
            console.print(f"[{'red' if i.level == 'error' else 'yellow'}]{escape(str(i))}[/]")
        console.print(f"[bold]{proj.rel(spec_path)}[/]: {len(s.attributes)} questions · {len(errors)} error(s), "
                      f"{len(issues) - len(errors)} warning(s)")
    if errors:
        if not as_json:
            console.print("fix the errors in the spec, then run [cyan]lattice check[/] again")
        else:
            _print_json({"ok": False, "issues": [i.to_dict() for i in issues]})
        raise typer.Exit(1)
    ds = proj.dataset()
    tagger = _tagger(spec_path, backend, device)
    if n and not as_json:
        with console.status("loading the model and previewing…"):
            df = tagger.preview(ds, n=n)
        console.print(_answers_table(df, tagger.spec, title=f"preview: first {len(df)} rows"))
    labels = proj.labels_file()
    if labels is None:
        if as_json:
            _print_json({"ok": True, "calibrated": False, "next": "lattice label"})
            return
        console.print("no labels yet, so the questions cannot be measured. next: [cyan]lattice label --auto[/] "
                      "(or [cyan]lattice label[/] to label by hand)")
        return
    out, dis = proj.calibration_path(spec_path), proj.disagreements_path(spec_path)
    with console.status(f"measuring {len(s.attributes)} questions against {proj.rel(labels)}…"):
        rep = do_calibrate(tagger, ds, labels, out=out, disagreements_out=dis)
    table = rep.table()
    if as_json:
        _print_json({"ok": True, "calibrated": True, "calibration": str(out),
                     "report": table.to_dict(orient="records"), "warnings": rep.warnings})
        return
    _print_calibration(rep, table, Path(proj.rel(out)), Path(proj.rel(dis)), hint=False)
    counts = table["status"].value_counts().to_dict()
    n_fail, n_weak = counts.get("failing", 0), counts.get("weak", 0)
    console.print(f"[bold]{counts.get('trusted', 0)} trusted[/], {n_weak} weak, {n_fail} failing.")
    if n_fail:
        console.print("failing questions are not reliable enough to run on their own. Lift them: rephrase them "
                      f"in {proj.rel(spec_path)} and run [cyan]lattice check[/] again, or fine-tune with "
                      "[cyan]lattice improve[/]; or remove them from the spec. To run anyway, with their answers "
                      "flagged for review: [cyan]lattice run --force[/]")
    else:
        console.print("next: [cyan]lattice run[/]" +
                      (" (weak questions are flagged for review; [cyan]lattice improve[/] can lift them)"
                       if n_weak else ""))


@app.command(rich_help_panel=EVERYDAY)
@_handle_errors
def results(where: Annotated[str | None, typer.Option(
                "--where", "-w", help="Only rows matching this, e.g. \"sizing_issue == 'yes' and rating >= 4\".")]
            = None,
            out: Annotated[Path | None, typer.Option("--out", "-o", help="With --where: save matching rows.")]
            = None,
            limit: Annotated[int, typer.Option(help="With --where: rows to show.")] = 10,
            file: Annotated[Path | None, typer.Option(
                "--file", help="A tagged file (default: the project's latest run).")] = None,
            as_json: JsonOpt = False) -> None:
    """Counts per question, or the rows matching --where."""
    output = file or _latest_output()
    if where is None:
        if out is not None:
            raise ValueError("--out saves the rows matching --where; add --where")
        summary(output, as_json=as_json, top=10)
        if not as_json:
            console.print("filter rows: [cyan]lattice results --where \"<question> == 'yes'\"[/]")
    else:
        filter_cmd(output, where, limit=limit, out=out, text_col=None, as_json=as_json)


@app.command(rich_help_panel=EVERYDAY)
@_handle_errors
def improve(epochs: Annotated[int, typer.Option(help="Training passes over the labelled rows.")] = 4,
            cpu: Annotated[bool, typer.Option(
                "--cpu", help="Train on this computer's CPU even though it takes hours.")] = False,
            n: Annotated[int, typer.Option("-n", help="Training rows to pick, if none are labelled yet.")] = 300,
            auto: Annotated[bool, typer.Option(
                "--auto", help="Label the training rows automatically with Claude (sends them to Anthropic's "
                "API), then carry on training.")] = False,
            model: ModelOpt = None,
            device: DeviceOpt = None, backend: BackendOpt = None) -> None:
    """Fine-tune the model on more labelled rows, re-measure, and switch if it is better."""
    from lattice.autolabel import AutoLabelError
    from lattice.calibrate import calibrate as do_calibrate
    from lattice.finetune import export_finetune, spec_with_checkpoint
    from lattice.finetune import finetune as do_finetune
    from lattice.spec import Spec
    from lattice.workflow import (
        COLAB_URL,
        checkpoint_ref,
        compare,
        cpu_hours,
        detect_device,
        draw_sample,
        is_better,
        label_instructions,
        load_calibration,
        sample_label_status,
        train_settings,
    )

    proj = _project(required=True)
    base_path = proj.base_spec_path
    base = Spec.load(base_path)
    graded = proj.labels_file()
    if graded is None:
        raise FileNotFoundError("label a test set first, so the improvement can be measured: run "
                                "`lattice label`, then `lattice check`")
    # 1. training labels
    train_labels = proj.labels_file(training=True)
    ids, done = sample_label_status(proj, training=True)
    if train_labels is None or (auto and set(ids) - done):
        if not proj.sample_path(training=True).is_file():
            with console.status("picking training rows…"):
                _, _, k = draw_sample(proj, base_path, n, training=True)
            left = " (all the distinct rows left)" if k < n else ""
            console.print(f"step 1 of 2: picked {k} rows to train on{left}, none of them in your test set.")
        elif not auto:
            console.print("step 1 of 2: the training rows are waiting to be labelled.")
        if not auto:
            for line in label_instructions(proj, training=True):
                console.print(line)
            return
        _auto_label(proj, base_path, True, model)
        train_labels = proj.labels_file(training=True)
        if train_labels is None:
            raise AutoLabelError("no training rows got labels; run `lattice improve --auto` again")
    ds = proj.dataset()
    # 2. baseline measurement of the base spec
    base_cal_path = proj.calibration_path(base_path)
    before = load_calibration(base_cal_path)
    if before is None or before.spec_hash != base.hash():
        with console.status("measuring the current model first…"):
            do_calibrate(_tagger(base_path, backend, device), ds, graded, out=base_cal_path,
                         disagreements_out=proj.disagreements_path(base_path))
        before = load_calibration(base_cal_path)
    # 3. export
    data_dir, model_dir = proj.improve_dir / "data", proj.improve_dir / "model"
    res = export_finetune(base, ds, train_labels, data_dir, holdout_from=graded)
    items = sum(res["labels_per_question"].values())
    console.print(f"training data: {res['train_rows']} rows ({items} answers) · test set kept apart: "
                  f"{res['holdout_rows']} rows")
    for w in res["warnings"]:
        console.print(f"[yellow]warning:[/] {escape(w)}")
    # 4. hardware
    _, device = _backend_device(None, device)
    dev = detect_device(device)
    if dev == "cpu" and not cpu:
        hours = cpu_hours(items, epochs)
        console.print(f"[yellow]No GPU found.[/] Training here would take about [bold]{hours:.1f} hours[/] "
                      f"({epochs} epochs); on a free Colab GPU it takes minutes. Either:")
        console.print(f"  · open the GPU notebook: {COLAB_URL}\n"
                      f"    and upload {proj.rel(proj.data_path)}, {proj.rel(base_path)}, "
                      f"{proj.rel(train_labels)} and {proj.rel(graded)}")
        console.print("  · or train here anyway: [cyan]lattice improve --cpu[/] "
                      f"(lower it with --epochs {max(1, epochs // 2)})")
        return
    settings = train_settings(dev)
    console.print(f"fine-tuning on {dev} ({epochs} epochs" +
                  (f", about {cpu_hours(items, epochs):.1f} h" if dev == "cpu" else "") + ")…")
    summary_ = do_finetune(base, data_dir / "finetune_train.jsonl", model_dir, epochs=epochs, device=dev,
                           eval_jsonl=data_dir / "finetune_eval.jsonl", **settings)
    (model_dir / "lattice_finetune_summary.json").write_text(json.dumps(summary_, indent=2, default=str),
                                                             encoding="utf-8")
    new_path = proj.improved_spec_path
    spec_with_checkpoint(base, checkpoint_ref(model_dir, new_path)).save(new_path)
    # 5. re-measure on the same test set
    with console.status("measuring the improved model…"):
        do_calibrate(_tagger(new_path, backend, device), ds, graded, out=proj.calibration_path(new_path),
                     disagreements_out=proj.disagreements_path(new_path))
    after = load_calibration(proj.calibration_path(new_path))
    t = Table(title=f"before → after on your {before.n_labels} test rows")
    for c in ("question", "before", "after", "bal. acc."):
        t.add_column(c)
    colors = {"trusted": "green", "weak": "yellow", "failing": "red"}

    def fmt(v):
        return "-" if v is None or v != v else f"{v:.2f}"

    for r in compare(before, after):
        t.add_row(r["question"], f"[{colors.get(r['before'], 'dim')}]{r['before']}[/]",
                  f"[{colors.get(r['after'], 'dim')}]{r['after']}[/]",
                  f"{fmt(r['bal_before'])} → {fmt(r['bal_after'])}")
    console.print(t)
    if is_better(before, after):
        proj.spec = Path(os.path.relpath(new_path, proj.root)).as_posix()
        proj.save()
        console.print(f"[green]better[/]: the project now uses the improved model ({proj.spec}). "
                      "next: [cyan]lattice run[/]")
        console.print(f"[dim]to go back: lattice init --spec {Path(os.path.relpath(base_path, proj.root))}[/]")
    else:
        console.print("[yellow]not better[/], so the project keeps the original model. Label more training rows "
                      "(especially rare 'yes' cases) and run [cyan]lattice improve[/] again; to use it anyway: "
                      f"[cyan]lattice init --spec {Path(os.path.relpath(new_path, proj.root))}[/]")


# Help lists the everyday commands first, in workflow order.
_EVERYDAY_ORDER = ["init", "status", "label", "check", "run", "results", "improve"]


def _command_rank(item: tuple[int, Any]) -> tuple[int, int]:
    i, c = item
    name = c.name or c.callback.__name__.replace("_", "-")
    if name in _EVERYDAY_ORDER:
        return 0, _EVERYDAY_ORDER.index(name)
    return (2 if name == "version" else 1), i


app.registered_commands[:] = [c for _, c in sorted(enumerate(app.registered_commands), key=_command_rank)]


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
