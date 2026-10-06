import typer
from rich.console import Console

from democracia import __version__
from democracia.ingestion.pipeline import run_ingestion

app = typer.Typer(
    name="democracia",
    help="CLI para o projeto DemocracIA - Eleições 2026",
    add_completion=False,
)
console = Console()


@app.command()
def version():
    """Exibe a versão atual do projeto."""
    console.print(f"[bold blue]DemocracIA[/bold blue] versão: [green]{__version__}[/green]")


@app.command()
def ingest(
    candidate: str | None = typer.Option(
        None,
        "--candidate",
        "-c",
        help="Slug do candidato para processar apenas um (ex: lula)",
    ),
):
    """Extrai, limpa e estrutura os PDFs dos planos de governo."""
    run_ingestion(candidate_slug=candidate)


def main():
    app()


if __name__ == "__main__":
    main()
