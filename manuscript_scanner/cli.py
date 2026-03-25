"""Command-line interface for the manuscript image scanner."""

import json
import sys
from pathlib import Path

import click

from .scanner import ManuscriptScanner


@click.group()
@click.version_option("0.1.0", prog_name="manuscript-scanner")
def cli() -> None:
    """AI-powered manuscript image scanner using Claude vision."""


@cli.command()
@click.argument("images", nargs=-1, required=True, metavar="IMAGE [IMAGE ...]")
@click.option(
    "--output", "-o",
    type=click.Path(dir_okay=False, writable=True),
    default=None,
    help="Save results as JSON to this file.",
)
@click.option(
    "--format", "-f",
    "output_format",
    type=click.Choice(["text", "json"], case_sensitive=False),
    default="text",
    show_default=True,
    help="Output format. 'text' streams the analysis; 'json' outputs structured data.",
)
@click.option(
    "--model", "-m",
    default="claude-opus-4-6",
    show_default=True,
    help="Claude model to use.",
)
@click.option(
    "--api-key",
    envvar="ANTHROPIC_API_KEY",
    default=None,
    help="Anthropic API key (defaults to ANTHROPIC_API_KEY env var).",
)
def scan(
    images: tuple[str, ...],
    output: str | None,
    output_format: str,
    model: str,
    api_key: str | None,
) -> None:
    """Scan one or more manuscript IMAGE files or URLs.

    Examples:

    \b
        # Stream analysis to terminal
        manuscript-scanner scan folio_001.jpg

    \b
        # Scan multiple images, save JSON results
        manuscript-scanner scan page1.png page2.png --output results.json

    \b
        # Analyse an image from a URL
        manuscript-scanner scan https://example.com/ms_page.jpg --format json
    """
    scanner = ManuscriptScanner(model=model, api_key=api_key)
    results = []
    use_streaming = output_format == "text" and output is None

    for image_source in images:
        if len(images) > 1 or output_format == "json":
            click.echo(f"\nScanning: {image_source}", err=True)
        else:
            click.echo(f"Scanning {image_source}…\n", err=True)
            click.echo("─" * 60)

        if use_streaming:
            # Stream tokens directly to stdout for a single-file text scan
            analysis = scanner.scan(
                image_source,
                on_token=lambda t: click.echo(t, nl=False),
            )
            click.echo()  # final newline
        else:
            # Non-streaming: collect full response quietly
            analysis = scanner.scan(image_source)

        if analysis.error:
            click.echo(f"  Error: {analysis.error}", err=True)
            sys.exit(1)

        results.append(analysis.to_dict())

        if not use_streaming and output_format == "text" and output is None:
            click.echo(analysis.raw_analysis)
            click.echo("─" * 60)

    # JSON output
    if output_format == "json" or output is not None:
        payload = results if len(results) > 1 else results[0]
        json_text = json.dumps(payload, indent=2, ensure_ascii=False)

        if output:
            Path(output).write_text(json_text, encoding="utf-8")
            click.echo(f"Results saved to {output}", err=True)
        else:
            click.echo(json_text)


@cli.command()
@click.argument("results_file", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--field", "-f",
    type=click.Choice(
        ["transcription", "language", "script_type",
         "date_estimate", "physical_condition", "notable_features", "confidence"],
        case_sensitive=False,
    ),
    default="transcription",
    show_default=True,
    help="Which field to extract from the JSON results.",
)
def extract(results_file: str, field: str) -> None:
    """Extract a specific field from a JSON results file.

    Example:

    \b
        manuscript-scanner extract results.json --field transcription
    """
    data = json.loads(Path(results_file).read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else [data]

    for item in items:
        source = item.get("image_source", "?")
        value = item.get(field, "")
        if len(items) > 1:
            click.echo(f"[{source}]")
        click.echo(value or "(empty)")
        if len(items) > 1:
            click.echo()


def main() -> None:
    cli()
