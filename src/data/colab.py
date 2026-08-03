"""
Integração opcional com o Google Colab.

No notebook original o dataset vinha do Google Drive montado em /content/drive.
Aqui isso vira um utilitário opcional: fora do Colab a função não faz nada,
de modo que o mesmo pipeline roda localmente sem alterações.

===========================================================================
IMPORTANTE — RODANDO LOCALMENTE (fora do Colab)
===========================================================================

`mount_drive()` NÃO funciona no seu computador. Ela depende do pacote
`google.colab`, que só existe dentro do Colab; fora dele a função apenas
retorna False sem fazer nada. Não existe comando Python que autentique no
Google Drive a partir de um terminal comum.

Para rodar localmente com os dados que estão no Drive, o Drive precisa
aparecer como uma PASTA do sistema de arquivos. Passo a passo:

  1. Instale o Google Drive para Desktop:
         https://www.google.com/drive/download/

  2. Faça login com a conta que contém a pasta do dataset.

  3. O Drive será montado como uma letra de unidade (normalmente G:).
     Para descobrir qual, no PowerShell:
         Get-PSDrive -PSProvider FileSystem

  4. Marque a pasta do dataset como "Disponível off-line" (botão direito
     no Explorer). Sem isso, cada .npy é baixado sob demanda e a leitura
     dos 184 sinais fica muito lenta.

  5. Rode o pipeline apontando para o caminho do Drive:
         python -m src --data-dir "G:\\Meu Drive\\dados-tcc" --output-dir .\\resultados

Alternativa sem instalar nada: baixe a pasta do dataset pelo navegador e
aponte `--data-dir` para a cópia local.

Veja a seção "Acessando os dados" do README.md na raiz do projeto.
===========================================================================
"""


def in_colab() -> bool:
    """Indica se o código está sendo executado dentro do Google Colab."""
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def mount_drive(mount_point: str = "/content/drive", force_remount: bool = False) -> bool:
    """
    Monta o Google Drive quando executado no Colab.

    Retorna True se o Drive foi (ou já estava) montado, False fora do Colab.

    ATENÇÃO: fora do Colab esta função retorna False sem fazer nada — ela não
    tem como montar o Drive no seu computador. Para rodar localmente, instale
    o Google Drive para Desktop e aponte --data-dir para a unidade montada
    (ver o cabeçalho deste módulo).

    No próprio Colab, prefira montar o Drive numa célula do notebook:

        from google.colab import drive
        drive.mount('/content/drive')

    A opção `--mount-drive` da CLI falha quando o pipeline é chamado via
    `!python -m src`, porque a autenticação do Drive depende do kernel do
    notebook e não funciona em um subprocesso.
    """
    if not in_colab():
        return False

    from google.colab import drive  # import tardio: só existe no Colab

    drive.mount(mount_point, force_remount=force_remount)
    return True
