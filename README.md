# Trabalho de Ciência de Dados - Brasileirão (2006 a 2025)

Projeto da disciplina de Ciência de Dados. A ideia foi coletar dados históricos do Campeonato Brasileiro (Série A e Série B) na Wikipédia para tentar classificar a zona final dos times (G4, Meio de tabela ou Z4) usando Árvore de Decisão e KNN.

## Arquivos do projeto

- `01_crawler_scraping.py` - faz o crawler nas páginas da Wikipédia (2006 até 2025) e extrai as tabelas para `dados_brutos.csv`
- `02_preparacao_dados.py` - limpa os dados com Pandas e gera `dados_tratados.csv`
- `03_modelos_classificacao.py` - treina Árvore de Decisão e KNN, mostra as métricas e salva os gráficos na pasta `graficos/`
- `dados_brutos.csv` - dados do jeito que vieram do scraping (800 linhas)
- `dados_tratados.csv` - dados limpos (800 linhas, sem nulos)
- `resultados_metricas.txt` - saída com as métricas e regras da árvore
- `requirements.txt` - bibliotecas usadas

## Como rodar

Instale as dependências:

```bash
pip install -r requirements.txt
```

Depois rode os scripts na ordem:

```bash
python 01_crawler_scraping.py
python 02_preparacao_dados.py
python 03_modelos_classificacao.py
```

## O que foi feito no tratamento (Pandas)

Na coleta vieram alguns problemas normais de HTML, como marcação de campeão `(C)`, notas de rodapé coladas nos pontos (ex: `45 2` ou `62 [ b ]`) e sinal de menos diferente (`−`) no saldo de gols. O script `02_preparacao_dados.py` limpou isso, corrigiu 1 diferença no saldo de gols e preencheu os 180 valores faltantes de troca de técnico (anos mais antigos não tinham essa tabela) usando a mediana da divisão.

Para não dar cola para os modelos, as colunas `posicao`, `pontos` e `aproveitamento_pct` ficaram de fora do treinamento.

## Resultados e Conclusões

Nos testes com validação cruzada (5 folds) nos 800 registros:

- Árvore de Decisão (Entropia, max_depth=10): acurácia de 87,1%, precisão macro 85,9%, revocação macro 85,5% e F1-score 85,7%.
- KNN (K=15 com StandardScaler): acurácia de 87,1%, precisão macro 88,7%, revocação macro 82,3% e F1-score 84,9%.
- Na divisão 80% treino / 20% teste, a Árvore ficou com 86,9% de acurácia e o KNN com 85,0%.
