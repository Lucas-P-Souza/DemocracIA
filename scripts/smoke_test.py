import time

import ollama
import torch
from rich.console import Console
from sentence_transformers import SentenceTransformer

from democracia.settings import settings

console = Console()


def run_smoke_test() -> None:
    console.print("[bold blue]--- Iniciando Smoke Test DemocracIA ---[/bold blue]\n")

    cuda_available = torch.cuda.is_available()
    console.print(f"[bold]CUDA disponível:[/bold] {cuda_available}")

    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        console.print(f"[bold]GPU:[/bold] {gpu_name}")
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        console.print(f"[bold]VRAM Total:[/bold] {vram:.2f} GB\n")
    else:
        console.print("[bold red]Aviso: CUDA não está disponível. Rodando na CPU.[/bold red]\n")

    device = "cuda" if cuda_available else "cpu"

    console.print("[bold blue]Carregando modelo de Embeddings (bge-m3)...[/bold blue]")
    try:
        model_kwargs = {"torch_dtype": torch.float16} if cuda_available else {}
        embedder = SentenceTransformer("BAAI/bge-m3", device=device, model_kwargs=model_kwargs)

        sentences = [
            "A saúde pública precisa de mais investimentos.",
            "O orçamento da saúde deve ser ampliado no SUS.",
            "A taxa de juros do banco central está alta.",
        ]

        console.print("Gerando embeddings...")
        embeddings = embedder.encode(sentences, convert_to_tensor=True)
        console.print(f"Dimensão do embedding: {embeddings.shape[1]} (esperado 1024)")

        sim_1_2 = torch.nn.functional.cosine_similarity(
            embeddings[0].unsqueeze(0), embeddings[1].unsqueeze(0)
        ).item()
        sim_1_3 = torch.nn.functional.cosine_similarity(
            embeddings[0].unsqueeze(0), embeddings[2].unsqueeze(0)
        ).item()

        console.print(f"Similaridade Saúde-Saúde: {sim_1_2:.4f}")
        console.print(f"Similaridade Saúde-Economia: {sim_1_3:.4f}")

        if sim_1_2 > sim_1_3:
            console.print("[green]Teste de Embedding PASSOU.[/green]\n")
        else:
            console.print("[red]Teste de Embedding FALHOU.[/red]\n")

        del embedder
        if cuda_available:
            torch.cuda.empty_cache()

    except Exception as exc:
        console.print(f"[bold red]Erro no Embedding:[/bold red] {exc}\n")

    console.print(f"[bold blue]Testando Geração LLM (Ollama - {settings.llm_model})...[/bold blue]")
    try:
        start_time = time.time()
        response = ollama.chat(
            model=settings.llm_model,
            messages=[
                {
                    "role": "user",
                    "content": "Escreva uma frase de 10 palavras sobre o Brasil.",
                }
            ],
            options={"temperature": 0.0},
        )
        elapsed = time.time() - start_time

        msg = response["message"]["content"]
        eval_count = response.get("eval_count", 0)
        tokens_per_sec = eval_count / elapsed if elapsed > 0 else 0

        console.print(f"[bold]Resposta:[/bold] {msg}")
        console.print(f"Tempo: {elapsed:.2f}s")
        console.print(f"Velocidade: {tokens_per_sec:.2f} tokens/s")
        console.print("[green]Teste Ollama PASSOU.[/green]\n")

    except Exception as exc:
        console.print(f"[bold red]Erro no Ollama:[/bold red] {exc}\n")

    console.print("[bold blue]--- Smoke Test Concluído ---[/bold blue]")


if __name__ == "__main__":
    run_smoke_test()
