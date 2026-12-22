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

app = typer.Typer(
    name="lattice",
    help="Turn raw text into a table of calibrated yes/no attributes with Laya.\n\n"
         "Typical flow: profile -> frame -> validate -> preview -> teacher-sample -> calibrate -> run -> "
         "summary / filter.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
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


def _handle_errors(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from lattice.data import DataError
        from lattice.expr import ExprError
        from lattice.runner import RunError
        from lattice.spec import SpecError

        try:
            return fn(*args, **kwargs)
        except (SpecError, DataError, ExprError, RunError, FileNotFoundError, FileExistsError, ImportError,
                ValueError) as e:
            err.print(f"[bold red]error:[/] {escape(str(e))}")
            raise typer.Exit(2) from None

    return wrapper


def _load_ds(file: Path, text_col, id_col, context_cols, sheet):
    from lattice.data import Dataset

    return Dataset.load(file, text_col=text_col, id_col=id_col, context_cols=context_cols or [], sheet=sheet)


def _tagger(spec_path: Path, backend: str | None, device: str | None, calibration: Path | None = None,
            allow_mismatch: bool = False):
    from lattice.tagger import Tagger

    kw: dict[str, Any] = {}
    if device and (backend or "laya") == "laya":
        kw["device"] = device
    return Tagger(spec_path, calibration=calibration, backend=backend, allow_mismatch=allow_mismatch, **kw)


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
@app.command()
def version() -> None:
    """Print the Lattice version."""
    console.print(f"lattice {__version__}")


@app.command()
@_handle_errors
def profile(file: Path, text_col: TextCol = None, id_col: IdCol = None, context_col: CtxCols = None,
            sheet: Sheet = None, sample: Annotated[int, typer.Option(help="Sample rows to show.")] = 30,
            seed: int = 0, as_json: JsonOpt = False) -> None:
    """Row count, length distribution, context-limit overflow, languages, duplicates and a sample."""
    from lattice.data import profile as do_profile

    ds = _load_ds(file, text_col, id_col, context_col, sheet)
    p = do_profile(ds, sample_n=sample, seed=seed)
    if as_json:
        _print_json(p.to_dict())
        return
    console.print(f"[bold]{file}[/]  text column: [cyan]{ds.text_col}[/]")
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


@app.command()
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


@app.command()
@_handle_errors
def validate(spec: Path,
             data: Annotated[Path | None, typer.Option("--data", help="Check questions are grounded in this data.")]
             = None,
             text_col: TextCol = None, sheet: Sheet = None,
             rows: Annotated[int | None, typer.Option("--rows", help="Rows to estimate runtime for.")] = None,
             show_info: Annotated[bool, typer.Option("--all", help="Also show info-level advice.")] = False,
             as_json: JsonOpt = False) -> None:
    """Lint a spec against the question-framing rules and estimate runtime. Exit 1 on errors."""
    from lattice.data import Dataset
    from lattice.data import profile as do_profile
    from lattice.lint import estimate_runtime
    from lattice.spec import Spec

    s = Spec.load(spec)
    sample = None
    n_rows = rows
    if data is not None:
        ds = Dataset.load(data, text_col=text_col, sheet=sheet)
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


@app.command()
@_handle_errors
def preview(file: Path, spec: Path, n: Annotated[int, typer.Option("-n", help="Rows to tag.")] = 20,
            seed: Annotated[int | None, typer.Option(help="Random rows with this seed (default: first n).")] = None,
            calibration: Annotated[Path | None, typer.Option("--calibration")] = None,
            text_col: TextCol = None, id_col: IdCol = None, context_col: CtxCols = None, sheet: Sheet = None,
            backend: BackendOpt = None, device: DeviceOpt = None, as_json: JsonOpt = False) -> None:
    """Tag a few rows and show the answers: a fast sanity check of the spec."""
    ds = _load_ds(file, text_col, id_col, context_col, sheet)
    tagger = _tagger(spec, backend, device, calibration)
    df = tagger.preview(ds, n=n, seed=seed)
    if as_json:
        _print_json(df.to_dict(orient="records"))
        return
    console.print(_answers_table(df, tagger.spec, title=f"preview: {len(df)} rows"))
    console.print("yes/no attributes are listed under the answer they got; choice and scale show their value. "
                  "--json for probabilities.")


@app.command("teacher-sample")
@_handle_errors
def teacher_sample_cmd(file: Path, spec: Path, n: Annotated[int, typer.Option("-n", help="Rows to label.")] = 100,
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


@app.command()
@_handle_errors
def calibrate(file: Path, spec: Path,
              labels: Annotated[Path, typer.Option("--labels", "-l", help="teacher_labels.jsonl or a filled CSV.")],
              out: Annotated[Path, typer.Option("--out", "-o")] = Path("calibration.json"),
              disagreements: Annotated[Path | None, typer.Option(help="CSV of teacher-model disagreements.")]
              = Path("disagreements.csv"),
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
    tagger = _tagger(spec, backend, device)
    targets = Targets(trusted_accuracy=target_accuracy, trusted_coverage=target_coverage,
                      weak_accuracy=weak_accuracy, trusted_balanced=target_balanced)
    rep = do_calibrate(tagger, ds, labels, out=out, targets=targets, disagreements_out=disagreements)
    table = rep.table()
    if as_json:
        _print_json({"calibration": str(out), "report": table.to_dict(orient="records"), "warnings": rep.warnings})
        return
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
    if n_fail:
        console.print(f"[red]{n_fail} failing question(s)[/]: rephrase and recalibrate, drop them, or fine-tune "
                      "(lattice finetune-export). `lattice run` refuses them unless --force.")


@app.command()
@_handle_errors
def run(file: Path, spec: Path,
        calibration: Annotated[Path | None, typer.Option("--calibration")] = None,
        out: Annotated[Path | None, typer.Option("--out", "-o", help="Default: <input>_tagged.<ext>")] = None,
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
    """Tag the full dataset (resumable: rerun the same command after an interruption)."""
    from lattice.output import default_output_path
    from lattice.runner import run as do_run

    ds = _load_ds(file, text_col, id_col, context_col, sheet)
    out = out or default_output_path(file, out_format)
    tagger = _tagger(spec, backend, device, calibration, allow_mismatch)
    res = do_run(tagger, ds, out, checkpoint_every=checkpoint_every, resume=not restart, force=force,
                 out_format=out_format, progress=not (no_progress or as_json),
                 keep_checkpoints=keep_checkpoints)
    if as_json:
        _print_json(res.__dict__)
        return
    for w in res.warnings:
        console.print(f"[yellow]warning:[/] {escape(w)}")
    msg = f"wrote [bold]{res.output}[/]: {res.rows} rows"
    if res.resumed:
        msg += f" ({res.resumed} resumed from checkpoint)"
    console.print(msg + f", {res.needs_review} need review · manifest {res.manifest}")
    console.print(f"next: [cyan]lattice summary {res.output}[/]")


@app.command()
@_handle_errors
def summary(output: Path, as_json: JsonOpt = False,
            top: Annotated[int, typer.Option(help="Co-occurring pairs to show.")] = 10) -> None:
    """Per-attribute distribution, unsure and review rates, top co-occurrences."""
    from lattice.output import read_output
    from lattice.output import summary as do_summary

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


@app.command("filter")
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


@app.command()
@_handle_errors
def warmup(spec: Annotated[Path | None, typer.Argument(help="Spec whose checkpoint to load.")] = None,
           language: Annotated[str, typer.Option(help="en | multilingual | auto")] = "en",
           device: DeviceOpt = None) -> None:
    """Download and load the Laya checkpoint ahead of time (about 650-810 MB, once)."""
    from lattice.backends.laya import LayaBackend
    from lattice.spec import Spec

    if spec is not None:
        s = Spec.load(spec)
        b = LayaBackend(checkpoint=s.backend.checkpoint, revision=s.backend.revision, device=device or s.backend.device)
        language = s.language
    else:
        b = LayaBackend(device=device)
    with console.status("downloading / loading Laya…"):
        b.warmup(language)
    console.print(f"ready: {b.info()}")


@app.command("finetune-export")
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


@app.command()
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


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
