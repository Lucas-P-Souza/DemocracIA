import typer
import yaml
from rich.console import Console
from rich.table import Table

from democracia.settings import PROJECT_ROOT

app = typer.Typer(help="CLI para o projeto DemocracIA")
console = Console()


def _resolve_slugs(slug: str | None) -> list[str]:
    if slug:
        return [slug]
    config_path = PROJECT_ROOT / "config" / "candidates.yaml"
    with open(config_path) as f:
        data = yaml.safe_load(f)
    return [c["slug"] for c in data.get("candidates", [])]


@app.command()
def ingest(
    slug: str | None = typer.Option(None, help="Slug do candidato"),
    force: bool = False,
) -> None:
    """Executa o pipeline de ingestão de PDFs para Markdown."""
    from democracia.ingestion.pipeline import run_ingestion

    for target_slug in _resolve_slugs(slug):
        try:
            run_ingestion(target_slug, force=force)
            console.print(f"[green]Ingestão de '{target_slug}' concluída com sucesso.[/green]")
        except Exception as exc:
            console.print(f"[red]Erro ao ingerir '{target_slug}': {exc}[/red]")


@app.command()
def index(
    slug: str | None = typer.Option(None, help="Slug do candidato"),
    rebuild: bool = False,
) -> None:
    """Gera chunks, embeddings e insere no VectorDB."""
    from democracia.indexing.pipeline import run_indexing

    for target_slug in _resolve_slugs(slug):
        try:
            run_indexing(target_slug, rebuild=rebuild)
            console.print(f"[green]Indexação de '{target_slug}' concluída com sucesso.[/green]")
        except Exception as exc:
            console.print(f"[red]Erro ao indexar '{target_slug}': {exc}[/red]")


@app.command()
def search(
    query: str,
    candidate: str = typer.Option(..., help="Slug do candidato"),
    no_rerank: bool = False,
    dense_only: bool = False,
) -> None:
    """Realiza busca no VectorDB e exibe os resultados."""
    from democracia.retrieval.search import search as run_search

    results = run_search(
        query=query,
        candidates=[candidate],
        use_dense=True,
        use_bm25=not dense_only,
        use_rerank=not no_rerank,
    )

    chunks = results.get(candidate, [])
    if not chunks:
        console.print("[yellow]Nenhum resultado encontrado.[/yellow]")
        return

    table = Table(title=f"Resultados da Busca para '{candidate}'")
    table.add_column("Rank", justify="right", style="cyan", no_wrap=True)
    table.add_column("Página", justify="right", style="magenta")
    table.add_column("Seção", style="green")
    table.add_column("Score", justify="right", style="yellow")
    table.add_column("Trecho", style="white")

    for i, res in enumerate(chunks, start=1):
        chunk = res.chunk
        score = (
            f"{res.rerank_score:.3f}"
            if res.rerank_score is not None
            else f"{res.rrf_score or 0.0:.3f} (RRF)"
        )
        preview = chunk.text[:100].replace("\n", " ") + "..."
        table.add_row(str(i), str(chunk.start_page), chunk.section_path, score, preview)

    console.print(table)


@app.command()
def ask(
    query: str,
    candidate: list[str] | None = typer.Option(None, help="Slugs dos candidatos"),
    model: str | None = typer.Option(None, help="Modelo LLM a usar"),
) -> None:
    """Faz uma pergunta ao LLM com base nos planos de governo."""
    console.print(f"[yellow]Q&A sobre '{query}' não implementado ainda.[/yellow]")


@app.command()
def classify() -> None:
    """Aplica o classificador de tema a todos os chunks."""
    console.print("[yellow]Classificação não implementada ainda.[/yellow]")


@app.command()
def build_comparisons(
    theme: str | None = typer.Option(None, help="Tema específico"),
    force: bool = False,
) -> None:
    """Constrói os resumos comparativos offline."""
    console.print("[yellow]Build comparisons não implementado ainda.[/yellow]")


@app.command()
def build_game() -> None:
    """Seleciona trechos e gera o banco de perguntas mascaradas para o Jogo."""
    console.print("[yellow]Build game não implementado ainda.[/yellow]")


if __name__ == "__main__":
    app()
