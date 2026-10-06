import typer
from rich.console import Console

from democracia import __version__
from democracia.indexing.pipeline import run_indexing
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


@app.command()
def index(
    candidate: str | None = typer.Option(
        None,
        "--candidate",
        "-c",
        help="Slug do candidato para indexar apenas um (ex: lula)",
    ),
    rebuild: bool = typer.Option(
        False,
        "--rebuild",
        "-r",
        help="Apaga o índice existente antes de indexar",
    ),
):
    """Gera chunks, embeddings e constrói os índices ChromaDB e BM25."""
    run_indexing(candidate_slug=candidate, rebuild=rebuild)


def main():
    app()


if __name__ == "__main__":
    main()
