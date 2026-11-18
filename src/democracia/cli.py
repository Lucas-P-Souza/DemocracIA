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
    from democracia.generation.llm_client import LLMUnavailableError, get_llm_client
    from democracia.generation.pipeline import answer
    from democracia.generation.reporting import describe_discards, describe_llm_error
    from democracia.indexing.embed import Embedder
    from democracia.settings import settings

    client = get_llm_client(component="chatbot", model=model) if model else None
    targets = candidate if candidate else None
    embedder = Embedder(settings.embed_model, device="cpu", fp16=False)

    console.print(f"[bold blue]Pergunta:[/bold blue] {query}")
    try:
        result = answer(question=query, candidates=targets, client=client, embedder=embedder)
    except LLMUnavailableError as exc:
        console.print(f"[red]{describe_llm_error(exc)}[/red]")
        raise typer.Exit(code=1) from exc
    finally:
        embedder.unload()

    discard_note = describe_discards(result)
    if result.abstain:
        console.print(f"[yellow]Abstenção:[/yellow] {result.abstain_reason}")
        if discard_note:
            console.print(f"[dim]{discard_note}[/dim]")
        return

    console.print("\n[bold green]Resposta Verificada:[/bold green]")
    for idx, stmt in enumerate(result.verified_statements, start=1):
        console.print(f"[{idx}] {stmt.text}")
        for cit in stmt.citations:
            console.print(f'    [dim]• Citação ({cit.chunk_id}): "{cit.literal_excerpt}"[/dim]')

    if discard_note:
        console.print(f"\n[dim]Nota: {discard_note}[/dim]")

    if result.sources:
        table = Table(title="\nFontes Utilizadas")
        table.add_column("Candidato", style="cyan")
        table.add_column("Pág.", justify="right", style="magenta")
        table.add_column("Seção", style="green")
        table.add_column("Score", justify="right", style="yellow")

        seen: set[str] = set()
        for src in result.sources:
            if src.chunk.chunk_id in seen:
                continue
            score_str = f"{src.rerank_score:.3f}" if src.rerank_score is not None else "-"
            table.add_row(
                src.chunk.candidate,
                str(src.chunk.start_page),
                src.chunk.section_path,
                score_str,
            )
        console.print(table)


@app.command()
def classify(
    slug: str | None = typer.Option(None, help="Slug do candidato (opcional)"),
) -> None:
    """Aplica o classificador de tema e propostas a todos os chunks."""
    from democracia.classify.apply import apply_classification

    console.print("[bold blue]Executando classificação temática e de propostas...[/bold blue]")
    count = apply_classification(candidate_slug=slug)
    console.print(f"[green]Classificação concluída com sucesso para {count} chunks.[/green]")


@app.command()
def build_comparisons(
    theme: str | None = typer.Option(None, help="Tema específico"),
    force: bool = False,
) -> None:
    """Constrói os resumos comparativos offline."""
    from democracia.comparator.build import build_comparisons as run_build

    console.print("[bold blue]Construindo comparações temáticas offline...[/bold blue]")
    generated = run_build(theme_id=theme, force=force)
    for tid, path in generated.items():
        console.print(f"[green]Tema '{tid}' processado com sucesso: {path}[/green]")


@app.command()
def build_game(
    target_per_candidate: int = typer.Option(16, help="Meta de questões aprovadas por candidato"),
) -> None:
    """Seleciona trechos e gera o banco de perguntas mascaradas para o Jogo."""
    from democracia.game.build_questions import build_game_questions

    console.print("[bold blue]Gerando banco de perguntas mascaradas para o Jogo...[/bold blue]")
    questions = build_game_questions(target_per_candidate=target_per_candidate)
    console.print(
        f"[green]Banco do Jogo gerado com sucesso: {len(questions)} questões aprovadas.[/green]"
    )


if __name__ == "__main__":
    app()
