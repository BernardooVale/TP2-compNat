# TP2 - Computação Natural: Ajuste de k-NN com Pesos via PSO

Implementação completa do trabalho prático de **Otimização por Enxame de Partículas (PSO)** aplicada ao ajuste de pesos de atributos e do número de vizinhos $k$ de um classificador **k-NN ponderado**, conforme o roteiro em [`guia.md`](guia.md).

## Estrutura do Projeto

- [`tp2_pso_knn.ipynb`](tp2_pso_knn.ipynb): Notebook principal contendo todas as definições (célula única de imports e funções/classes), verificação contra o `scikit-learn`, comparações obrigatórias, estudo de sensibilidade de parâmetros (incluindo topologia global vs. anel), seleção iterativa pela *fitness* LOO, análise do tamanho da amostra, análise dos pesos/ruído e exportação de resultados.
- [`dados/`](dados): Bases `aurora`, `boreal` e `caatinga` (`*-train.csv` e `*-test.csv`).
- [`requirements.txt`](requirements.txt): Dependências Python necessárias.
- `resultados/` *(criado ao executar)*: Cache em `.pkl` das execuções (permite retomar execuções interrompidas sem recomputar) e tabelas consolidadas (`.csv` e `.md`) para o relatório.
- `figuras/` *(criado ao executar)*: Gráficos em PNG (300 DPI) gerados durante os experimentos.

## Como Configurar e Executar

1. Ative o ambiente virtual e instale as dependências:

```powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Execute o notebook [`tp2_pso_knn.ipynb`](tp2_pso_knn.ipynb) pelo VS Code, JupyterLab ou `nbconvert`:

```powershell
jupyter notebook tp2_pso_knn.ipynb
```

> **Dica:** Os experimentos utilizam paralelismo (`N_JOBS = -1` via `joblib`) e cache automático por chave em `resultados/cache/`. Caso queira forçar a reexecução de tudo do zero, ajuste `FORCE_RECOMPUTE = True` na célula de configuração.
