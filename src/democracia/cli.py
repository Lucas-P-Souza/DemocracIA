import typer
from rich.console import Console

from democracia import __version__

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


def main():
    app()


if __name__ == "__main__":
    main()
